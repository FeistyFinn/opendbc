#!/usr/bin/env python3
import itertools
import unittest
import numpy as np

from opendbc.car.lateral import get_max_angle_delta_vm, get_max_angle_vm
from opendbc.car.tesla.teslacan import get_steer_ctrl_type
from opendbc.car.tesla.values import CANBUS, CarControllerParams, STEER_DISENGAGE_THRESHOLD, TeslaSafetyFlags, TeslaFlags
from opendbc.car.tesla.carcontroller import get_safety_CP
from opendbc.car.structs import CarParams
from opendbc.car.vehicle_model import VehicleModel
from opendbc.can import CANDefine
import opendbc.safety.tests.common as common
from opendbc.safety.tests.libsafety import libsafety_py
from opendbc.safety.tests.common import CANPackerSafety, away_round, round_speed, speeds_within_delta

from opendbc.sunnypilot.car.tesla.values import TeslaSafetyFlagsSP

MSG_DAS_steeringControl = 0x488
MSG_APS_eacMonitor = 0x27d
MSG_DAS_Control = 0x2b9
def round_angle(apply_angle, can_offset=0):
  apply_angle_can = (apply_angle + 1638.35) / 0.1 + can_offset
  # 0.49999_ == 0.5
  rnd_offset = 1e-5 if apply_angle >= 0 else -1e-5
  return away_round(apply_angle_can + rnd_offset) * 0.1 - 1638.35


TESLA_DBC = "tesla_model3_party"


class TestTeslaSafetyBase(common.CarSafetyTest, common.AngleSteeringSafetyTest, common.LongitudinalAccelSafetyTest):

  DBC = TESLA_DBC
  SAFETY_MODEL = CarParams.SafetyModel.tesla

  RELAY_MALFUNCTION_ADDRS = {0: (MSG_DAS_steeringControl, MSG_APS_eacMonitor)}
  FWD_BLACKLISTED_ADDRS = {2: [MSG_DAS_steeringControl, MSG_APS_eacMonitor]}
  TX_MSGS = [[MSG_DAS_steeringControl, 0], [MSG_APS_eacMonitor, 0], [MSG_DAS_Control, 0]]

  STANDSTILL_THRESHOLD = 0.1

  # Angle control limits
  STEER_ANGLE_MAX = 360  # deg
  DEG_TO_CAN = 10

  # Real time limits
  LATERAL_FREQUENCY = 50  # Hz

  # Long control limits
  MAX_ACCEL = 2.0
  MIN_ACCEL = -3.48
  INACTIVE_ACCEL = 0.0

  cnt_angle_cmd = 0

  def _get_steer_cmd_angle_max(self, speed):
    return get_max_angle_vm(max(speed, 1), self.VM, CarControllerParams)

  def test_no_disengage_on_gas(self):
    # Tesla keeps longitudinal actuation available during gas override (cooperative driving),
    # unlike the base behavior which blocks longitudinal while the gas pedal is pressed.
    self._rx(self._user_gas_msg(0))
    self.safety.set_controls_allowed(True)
    self._rx(self._user_gas_msg(self.GAS_PRESSED_THRESHOLD + 1))
    self.assertTrue(self.safety.get_controls_allowed())
    self.assertTrue(self.safety.get_longitudinal_allowed())

  def test_longitudinal_allowed_on_gas_reset_on_mode_change(self):
    # the opt-in is safety mode state: setting any other safety mode resets it, so it never leaks past Tesla
    self.safety.set_controls_allowed(True)
    self.safety.set_gas_pressed_prev(True)
    self.assertTrue(self.safety.get_longitudinal_allowed())
    self.safety.set_safety_hooks(CarParams.SafetyModel.toyota, 0)
    self.safety.set_controls_allowed(True)
    self.safety.set_gas_pressed_prev(True)
    self.assertFalse(self.safety.get_longitudinal_allowed())

  def test_gas_pedal_rx_checked(self):
    # VTB: gas is the pedal position (DI_systemStatus DI_accelPedalPos), as upstream, RX checked in every Tesla RX table:
    # the rx hook reads only RX checked msgs. DI_speed bit 34 (DI_accelPedalPressed) latches with the pedal at zero
    # travel and must not set gas, see opendbc/sunnypilot/car/tesla/tests/test_gas_pressed_lockstep.py. The packer drops an
    # unknown signal name silently, so the bit is asserted on the built frame: the test cannot pass without setting it
    cfg = self.safety.safety_a.setup.current_safety_config
    checks = [cfg.rx_checks[i].msg for i in range(cfg.rx_checks_len)]
    gas = [msgs[0] for msgs in checks if msgs[0].addr == 0x118]
    self.assertEqual(1, len(gas))
    self.assertEqual((0x118, 0, 8, 100, 15), (gas[0].addr, gas[0].bus, gas[0].len, gas[0].frequency, gas[0].max_counter))
    self.assertFalse(gas[0].ignore_checksum or gas[0].ignore_counter or gas[0].ignore_frequency_check)
    for pressed_bit, position in itertools.product((0, 1), (0, 1)):
      with self.subTest(pressed_bit=pressed_bit, position=position):
        self._rx(self._user_gas_msg(position))
        speed = self.packer.make_can_msg_safety("DI_speed", 0, {"DI_accelPedalPressed": pressed_bit})
        self.assertEqual(pressed_bit, (speed.data[4] >> 2) & 1)
        self._rx(speed)
        self.assertEqual(bool(position), self.safety.get_gas_pressed_prev())

  def setUp(self):
    super().setUp()
    self.VM = VehicleModel(get_safety_CP())
    self.define = CANDefine(TESLA_DBC)
    self.acc_states = {d: v for v, d in self.define.dv["DAS_control"]["DAS_accState"].items()}
    self.autopark_states = {d: v for v, d in self.define.dv["DI_state"]["DI_autoparkState"].items()}
    self.active_autopark_states = [self.autopark_states[s] for s in ('ACTIVE', 'COMPLETE', 'SELFPARK_STARTED')]

    self.steer_control_types = {d: v for v, d in self.define.dv["DAS_steeringControl"]["DAS_steeringControlType"].items()}

  def _angle_cmd_msg(self, angle: float, state: bool | int, increment_timer: bool = True, bus: int = 0):
    # If FSD 14, translate steer control type to new flipped definition
    if self.safety.get_current_safety_param() & TeslaSafetyFlags.FSD_14:
      state = get_steer_ctrl_type(TeslaFlags.FSD_14, int(state))

    values = {"DAS_steeringAngleRequest": angle, "DAS_steeringControlType": int(state)}
    if increment_timer:
      self.safety.set_timer(self.cnt_angle_cmd * int(1e6 / self.LATERAL_FREQUENCY))
      self.__class__.cnt_angle_cmd += 1
    return self.packer.make_can_msg_safety("DAS_steeringControl", bus, values)

  def _angle_meas_msg(self, angle: float, hands_on_level: int = 0, eac_status: int = 1, eac_error_code: int = 0,
                      torsion_bar_torque: float = 0.0):
    values = {"EPAS3S_internalSAS": angle, "EPAS3S_handsOnLevel": hands_on_level,
              "EPAS3S_torsionBarTorque": torsion_bar_torque,
              "EPAS3S_eacStatus": eac_status, "EPAS3S_eacErrorCode": eac_error_code}
    return self.packer.make_can_msg_safety("EPAS3S_sysStatus", 0, values)

  def _user_brake_msg(self, brake):
    values = {"ESP_driverBrakeApply": 2 if brake else 1}
    return self.packer.make_can_msg_safety("ESP_status", 0, values)

  # ESP_driverBrakeApply 0 is NotInit_orOff, 3 is Faulty_SNA
  RX_QUALITY_FLAGS = {
    "ESP_B": {"ESP_wheelSpeedsQF": (1,)},
    "ESP_status": {"ESP_driverBrakeApply": (1, 2)},
  }

  def _speed_msg(self, speed):
    values = {"DI_vehicleSpeed": speed * 3.6}
    return self.packer.make_can_msg_safety("DI_speed", 0, values)

  def _speed_msg_2(self, speed):
    values = {"ESP_vehicleSpeed": speed * 3.6, "ESP_wheelSpeedsQF": 1}
    return self.packer.make_can_msg_safety("ESP_B", 0, values)

  def _vehicle_moving_msg(self, speed: float):
    values = {"ESP_vehicleStandstillSts": 1 if speed <= self.STANDSTILL_THRESHOLD else 0, "ESP_wheelSpeedsQF": 1}
    return self.packer.make_can_msg_safety("ESP_B", 0, values)

  def _user_gas_msg(self, gas):
    values = {"DI_accelPedalPos": gas}
    return self.packer.make_can_msg_safety("DI_systemStatus", 0, values)

  def _pcm_status_msg(self, enable, autopark_state=0):
    values = {
      "DI_cruiseState": 2 if enable else 0,
      "DI_autoparkState": autopark_state,
    }
    return self.packer.make_can_msg_safety("DI_state", 0, values)

  def _long_control_msg(self, set_speed, acc_state=0, jerk_limits=(0, 0), accel_limits=(0, 0), aeb_event=0, bus=0):
    values = {
      "DAS_setSpeed": set_speed,
      "DAS_accState": acc_state,
      "DAS_aebEvent": aeb_event,
      "DAS_jerkMin": jerk_limits[0],
      "DAS_jerkMax": jerk_limits[1],
      "DAS_accelMin": accel_limits[0],
      "DAS_accelMax": accel_limits[1],
    }
    return self.packer.make_can_msg_safety("DAS_control", bus, values)

  def _accel_msg(self, accel: float):
    # For common.LongitudinalAccelSafetyTest
    return self._long_control_msg(10, accel_limits=(accel, max(accel, 0)))

  def test_vehicle_speed_measurements(self):
    # OVERRIDDEN: 79.1667 is the max speed in m/s
    self._common_measurement_test(self._speed_msg, 0, 285 / 3.6, 1,
                                  self.safety.get_vehicle_speed_min, self.safety.get_vehicle_speed_max)

  def test_rx_hook_speed_mismatch(self):
    # TODO: overridden because of custom rounding
    # Tesla relies on speed for lateral limits close to ISO 11270, so it checks two sources
    for speed in np.arange(0, 40, 0.5):
      # match signal rounding on CAN
      speed = away_round(speed / 0.08 * 3.6) * 0.08 / 3.6
      for speed_delta in np.arange(-5, 5, 0.1):
        speed_2 = max(speed + speed_delta, 0)
        speed_2 = away_round(speed_2 * 2 * 3.6) / 2 / 3.6

        # Set controls allowed in between rx since first message can reset it
        self.assertTrue(self._rx(self._speed_msg(speed)))
        self.safety.set_controls_allowed(True)
        self.assertTrue(self._rx(self._speed_msg_2(speed_2)))

        within_delta = speeds_within_delta(speed, speed_2)
        self.assertEqual(self.safety.get_controls_allowed(), within_delta)

  def test_steering_wheel_disengage(self):
    # Tesla disengages when the user forcibly overrides the locked-in angle steering control
    # Either when the hands on level is high, or if there is a high angle rate fault
    for hands_on_level in range(4):
      for eac_status in range(8):
        for eac_error_code in range(16):
          self.safety.set_controls_allowed(True)

          should_disengage = hands_on_level >= 3 or (eac_status == 0 and eac_error_code == 9)
          self.assertTrue(self._rx(self._angle_meas_msg(0, hands_on_level=hands_on_level, eac_status=eac_status,
                                                        eac_error_code=eac_error_code)))
          self.assertNotEqual(should_disengage, self.safety.get_controls_allowed())
          self.assertEqual(should_disengage, self.safety.get_steering_disengage_prev())

          # Should not recover
          self.assertTrue(self._rx(self._angle_meas_msg(0, hands_on_level=0, eac_status=1, eac_error_code=0)))
          self.assertNotEqual(should_disengage, self.safety.get_controls_allowed())
          self.assertFalse(self.safety.get_steering_disengage_prev())

  def test_cruise_states(self):
    for state in range(8):
      self._rx(self._pcm_status_msg(False))
      self._rx(self.packer.make_can_msg_safety("DI_state", 0, {"DI_cruiseState": state}))
      self.assertEqual(state in (2, 3, 4, 6, 7), self.safety.get_controls_allowed())

  def test_steering_wheel_torque_disengage(self):
    for torsion_bar_torque, should_disengage in (
      (-STEER_DISENGAGE_THRESHOLD - 0.01, True),
      (-STEER_DISENGAGE_THRESHOLD, False),
      (STEER_DISENGAGE_THRESHOLD, False),
      (STEER_DISENGAGE_THRESHOLD + 0.01, True),
    ):
      self.safety.set_controls_allowed(True)

      self.assertTrue(self._rx(self._angle_meas_msg(0, torsion_bar_torque=torsion_bar_torque)))
      self.assertNotEqual(should_disengage, self.safety.get_controls_allowed())
      self.assertEqual(should_disengage, self.safety.get_steering_disengage_prev())

      # Should not recover
      self.assertTrue(self._rx(self._angle_meas_msg(0)))
      self.assertNotEqual(should_disengage, self.safety.get_controls_allowed())
      self.assertFalse(self.safety.get_steering_disengage_prev())

  def test_autopark_summon_while_enabled(self):
    # We should not respect Autopark that activates while controls are allowed
    self._rx(self._pcm_status_msg(True, 0))

    self._rx(self._pcm_status_msg(True, self.autopark_states["SELFPARK_STARTED"]))
    self.assertTrue(self.safety.get_controls_allowed())
    self.assertTrue(self._tx(self._angle_cmd_msg(0, True)))
    self.assertTrue(self._tx(self._long_control_msg(0, acc_state=self.acc_states["ACC_CANCEL_GENERIC_SILENT"])))

    # We should still not respect Autopark if we disengage cruise
    self._rx(self._pcm_status_msg(False, self.autopark_states["SELFPARK_STARTED"]))
    self.assertFalse(self.safety.get_controls_allowed())
    self.assertTrue(self._tx(self._angle_cmd_msg(0, False)))
    self.assertTrue(self._tx(self._long_control_msg(0, acc_state=self.acc_states["ACC_CANCEL_GENERIC_SILENT"])))

  def test_autopark_summon_behavior(self):
    for autopark_state in range(16):
      self._rx(self._pcm_status_msg(False, 0))

      # We shouldn't allow controls if Autopark is an active state
      autopark_active = autopark_state in self.active_autopark_states
      self._rx(self._pcm_status_msg(False, autopark_state))
      self._rx(self._pcm_status_msg(True, autopark_state))
      self.assertNotEqual(autopark_active, self.safety.get_controls_allowed())

      # We should also start blocking all inactive/active openpilot msgs
      self.assertNotEqual(autopark_active, self._tx(self._angle_cmd_msg(0, False)))
      self.assertNotEqual(autopark_active, self._tx(self._angle_cmd_msg(0, True)))
      self.assertNotEqual(autopark_active, self._tx(self._long_control_msg(0, acc_state=self.acc_states["ACC_CANCEL_GENERIC_SILENT"])))
      self.assertNotEqual(autopark_active or not self.LONGITUDINAL, self._tx(self._long_control_msg(0, acc_state=self.acc_states["ACC_ON"])))
      self.assertEqual(0 if autopark_active else -1, self.safety.safety_fwd_hook(2, MSG_APS_eacMonitor))

      # Regain controls when Autopark disables
      self._rx(self._pcm_status_msg(True, 0))
      self.assertTrue(self.safety.get_controls_allowed())
      self.assertTrue(self._tx(self._angle_cmd_msg(0, False)))
      self.assertTrue(self._tx(self._angle_cmd_msg(0, True)))
      self.assertTrue(self._tx(self._long_control_msg(0, acc_state=self.acc_states["ACC_CANCEL_GENERIC_SILENT"])))
      self.assertEqual(self.LONGITUDINAL, self._tx(self._long_control_msg(0, acc_state=self.acc_states["ACC_ON"])))

  def test_steering_control_type(self):
    # Only angle control is allowed (no LANE_KEEP_ASSIST, EMERGENCY_LANE_KEEP, or FSD)
    self.safety.set_controls_allowed(True)
    for steer_control_type in range(8):
      should_tx = steer_control_type in (self.steer_control_types["NONE"],
                                         self.steer_control_types["ANGLE_CONTROL"])
      self.assertEqual(should_tx, self._tx(self._angle_cmd_msg(0, state=steer_control_type)))

  def test_stock_lkas_passthrough(self):
    # TODO: make these generic passthrough tests
    no_lkas_msg = self._angle_cmd_msg(0, state=False)
    no_lkas_msg_cam = self._angle_cmd_msg(0, state=self.steer_control_types['NONE'], bus=2)
    lkas_msg_cam = self._angle_cmd_msg(0, state=self.steer_control_types['LANE_KEEP_ASSIST'], bus=2)

    # stock system sends no LKAS -> no forwarding, and OP is allowed to TX
    self.assertEqual(1, self._rx(no_lkas_msg_cam))
    self.assertEqual(-1, self.safety.safety_fwd_hook(2, no_lkas_msg_cam.addr))
    self.assertTrue(self._tx(no_lkas_msg))

    # stock system sends LKAS -> forwarding, and OP is not allowed to TX
    self.assertEqual(1, self._rx(lkas_msg_cam))
    self.assertEqual(0, self.safety.safety_fwd_hook(2, lkas_msg_cam.addr))
    self.assertFalse(self._tx(no_lkas_msg))

  def test_stock_lkas_not_latched_while_engaged(self):
    for controls_allowed, controls_allowed_lateral in ((False, False), (True, False), (False, True)):
      self.setUp()
      self.safety.set_controls_allowed(controls_allowed)
      self.safety.set_controls_allowed_lateral(controls_allowed_lateral)
      lkas_msg_cam = self._angle_cmd_msg(0, state=self.steer_control_types['LANE_KEEP_ASSIST'], bus=2)
      self.assertEqual(1, self._rx(lkas_msg_cam))
      engaged = controls_allowed or controls_allowed_lateral
      self.assertEqual(-1 if engaged else 0, self.safety.safety_fwd_hook(2, lkas_msg_cam.addr))

  def test_stock_steering_control_any_type_latches(self):
    # VTB: any car-initiated steering (DAS_steeringControlType other than NONE) latches while disengaged, not only LKAS
    for steer_control_type in range(8):
      self.setUp()
      msg_cam = self.packer.make_can_msg_safety("DAS_steeringControl", 2, {"DAS_steeringControlType": steer_control_type})
      self.assertEqual(1, self._rx(msg_cam))
      latched = steer_control_type != self.steer_control_types["NONE"]
      self.assertEqual(0 if latched else -1, self.safety.safety_fwd_hook(2, MSG_DAS_steeringControl), steer_control_type)
      self.assertEqual(not latched, self._tx(self._angle_cmd_msg(0, state=False)), steer_control_type)

  # Tesla uses get_max_angle_delta_vm and get_max_angle_vm for real lateral accel and jerk limits
  # TODO: integrate this into AngleSteeringSafetyTest
  def test_angle_cmd_when_enabled(self):
    # We properly test lateral acceleration and jerk below
    pass

  def test_lateral_accel_limit(self):
    for speed in np.linspace(0, 40, 100):
      speed = max(speed, 1)
      # match DI_vehicleSpeed rounding on CAN
      speed = round_speed(away_round(speed / 0.08 * 3.6) * 0.08 / 3.6)
      for sign in (-1, 1):
        self.safety.set_controls_allowed(True)
        self._reset_speed_measurement(speed + 1)  # safety fudges the speed

        # angle signal can't represent 0, so it biases one unit down
        angle_unit_offset = -1 if sign == -1 else 0

        # at limit (safety tolerance adds 1)
        max_angle = round_angle(get_max_angle_vm(speed, self.VM, CarControllerParams), angle_unit_offset + 1) * sign
        max_angle = np.clip(max_angle, -self.STEER_ANGLE_MAX, self.STEER_ANGLE_MAX)
        self.safety.set_desired_angle_last(round(max_angle * self.DEG_TO_CAN))

        self.assertTrue(self._tx(self._angle_cmd_msg(max_angle, True)))

        # 1 unit above limit
        max_angle_raw = round_angle(get_max_angle_vm(speed, self.VM, CarControllerParams), angle_unit_offset + 2) * sign
        max_angle = np.clip(max_angle_raw, -self.STEER_ANGLE_MAX, self.STEER_ANGLE_MAX)
        self._tx(self._angle_cmd_msg(max_angle, True))

        # at low speeds max angle is above 360, so adding 1 has no effect
        should_tx = abs(max_angle_raw) >= self.STEER_ANGLE_MAX
        self.assertEqual(should_tx, self._tx(self._angle_cmd_msg(max_angle, True)))

  def test_lateral_jerk_limit(self):
    for speed in np.linspace(0, 40, 100):
      speed = max(speed, 1)
      # match DI_vehicleSpeed rounding on CAN
      speed = round_speed(away_round(speed / 0.08 * 3.6) * 0.08 / 3.6)
      for sign in (-1, 1):  # (-1, 1):
        self.safety.set_controls_allowed(True)
        self._reset_speed_measurement(speed + 1)  # safety fudges the speed
        self._tx(self._angle_cmd_msg(0, True))

        # angle signal can't represent 0, so it biases one unit down
        angle_unit_offset = 1 if sign == -1 else 0

        # Stay within limits
        # Up
        max_angle_delta = round_angle(get_max_angle_delta_vm(speed, self.VM, CarControllerParams), angle_unit_offset) * sign
        self.assertTrue(self._tx(self._angle_cmd_msg(max_angle_delta, True)))

        # Don't change
        self.assertTrue(self._tx(self._angle_cmd_msg(max_angle_delta, True)))

        # Down
        self.assertTrue(self._tx(self._angle_cmd_msg(0, True)))

        # Inject too high rates
        # Up
        max_angle_delta = round_angle(get_max_angle_delta_vm(speed, self.VM, CarControllerParams), angle_unit_offset + 1) * sign
        self.assertFalse(self._tx(self._angle_cmd_msg(max_angle_delta, True)))

        # Don't change
        self.safety.set_desired_angle_last(round(max_angle_delta * self.DEG_TO_CAN))
        self.assertTrue(self._tx(self._angle_cmd_msg(max_angle_delta, True)))

        # Down
        self.assertFalse(self._tx(self._angle_cmd_msg(0, True)))

        # Recover
        self.assertTrue(self._tx(self._angle_cmd_msg(0, True)))
class TestTeslaStockSafety(TestTeslaSafetyBase):

  LONGITUDINAL = False

  def test_cancel(self):
    for acc_state in range(16):
      self.safety.set_controls_allowed(True)
      should_tx = acc_state == self.acc_states["ACC_CANCEL_GENERIC_SILENT"]
      self.assertFalse(self._tx(self._long_control_msg(0, acc_state=acc_state, accel_limits=(self.MIN_ACCEL, self.MAX_ACCEL))))
      self.assertEqual(should_tx, self._tx(self._long_control_msg(0, acc_state=acc_state)))

  def test_no_aeb(self):
    for aeb_event in range(4):
      should_tx = aeb_event == 0
      ret = self._tx(self._long_control_msg(10, acc_state=self.acc_states["ACC_CANCEL_GENERIC_SILENT"], aeb_event=aeb_event))
      self.assertEqual(ret, should_tx)

  def test_stock_aeb_no_cancel(self):
    # No passthrough logic since we always forward DAS_control,
    # but ensure we can't send cancel cmd while stock AEB is active
    no_aeb_msg = self._long_control_msg(10, acc_state=self.acc_states["ACC_CANCEL_GENERIC_SILENT"], aeb_event=0)
    no_aeb_msg_cam = self._long_control_msg(10, aeb_event=0, bus=2)
    aeb_msg_cam = self._long_control_msg(10, aeb_event=1, bus=2)

    # stock system sends no AEB -> no forwarding, and OP is allowed to TX
    self.assertEqual(1, self._rx(no_aeb_msg_cam))
    self.assertEqual(0, self.safety.safety_fwd_hook(2, no_aeb_msg_cam.addr))
    self.assertTrue(self._tx(no_aeb_msg))

    # stock system sends AEB -> forwarding, and OP is not allowed to TX
    self.assertEqual(1, self._rx(aeb_msg_cam))
    self.assertEqual(0, self.safety.safety_fwd_hook(2, aeb_msg_cam.addr))
    self.assertFalse(self._tx(no_aeb_msg))


class TestTeslaFSD14StockSafety(TestTeslaStockSafety):
  SAFETY_PARAM = TeslaSafetyFlags.FSD_14


class TestTeslaLongitudinalSafety(TestTeslaSafetyBase):
  SAFETY_PARAM = TeslaSafetyFlags.LONG_CONTROL

  RELAY_MALFUNCTION_ADDRS = {0: (MSG_DAS_steeringControl, MSG_APS_eacMonitor, MSG_DAS_Control)}
  FWD_BLACKLISTED_ADDRS = {2: [MSG_DAS_steeringControl, MSG_APS_eacMonitor, MSG_DAS_Control]}

  def test_no_aeb(self):
    for aeb_event in range(4):
      self.assertEqual(self._tx(self._long_control_msg(10, aeb_event=aeb_event)), aeb_event == 0)

  def test_stock_aeb_passthrough(self):
    no_aeb_msg = self._long_control_msg(10, aeb_event=0)
    no_aeb_msg_cam = self._long_control_msg(10, aeb_event=0, bus=2)
    aeb_msg_cam = self._long_control_msg(10, aeb_event=1, bus=2)

    # stock system sends no AEB -> no forwarding, and OP is allowed to TX
    self.assertEqual(1, self._rx(no_aeb_msg_cam))
    self.assertEqual(-1, self.safety.safety_fwd_hook(2, no_aeb_msg_cam.addr))
    self.assertTrue(self._tx(no_aeb_msg))

    # stock system sends AEB -> forwarding, and OP is not allowed to TX
    self.assertEqual(1, self._rx(aeb_msg_cam))
    self.assertEqual(0, self.safety.safety_fwd_hook(2, aeb_msg_cam.addr))
    self.assertFalse(self._tx(no_aeb_msg))

  def test_prevent_reverse(self):
    # Note: Tesla can reverse while at a standstill if both accel_min and accel_max are negative.
    self.safety.set_controls_allowed(True)

    # accel_min and accel_max are positive
    self.assertTrue(self._tx(self._long_control_msg(set_speed=10, accel_limits=(1.1, 0.8))))
    self.assertTrue(self._tx(self._long_control_msg(set_speed=0, accel_limits=(1.1, 0.8))))

    # accel_min and accel_max are both zero
    self.assertTrue(self._tx(self._long_control_msg(set_speed=10, accel_limits=(0, 0))))
    self.assertTrue(self._tx(self._long_control_msg(set_speed=0, accel_limits=(0, 0))))

    # accel_min and accel_max have opposing signs
    self.assertTrue(self._tx(self._long_control_msg(set_speed=10, accel_limits=(-0.8, 1.3))))
    self.assertTrue(self._tx(self._long_control_msg(set_speed=0, accel_limits=(0.8, -1.3))))
    self.assertTrue(self._tx(self._long_control_msg(set_speed=0, accel_limits=(0, -1.3))))

    # accel_min and accel_max are negative
    self.assertFalse(self._tx(self._long_control_msg(set_speed=10, accel_limits=(-1.1, -0.6))))
    self.assertFalse(self._tx(self._long_control_msg(set_speed=0, accel_limits=(-0.6, -1.1))))
    self.assertFalse(self._tx(self._long_control_msg(set_speed=0, accel_limits=(-0.1, -0.1))))


class TestTeslaFSD14LongitudinalSafety(TestTeslaLongitudinalSafety):
  SAFETY_PARAM = TeslaSafetyFlags.LONG_CONTROL | TeslaSafetyFlags.FSD_14


class TestTeslaGearIgnition(common.CanIgnitionSafetyTest):
  # VTB: DI_gear (0x118) drives ignition, not upstream's VCFRONT_vehiclePowerState (0x221), which reads DRIVE while in
  # Park and would undo go-offroad-on-Park. Never bind 0x221 to ignition here.
  DBC = TESLA_DBC
  IGNITION_VALUES = range(1, 5)  # DI_GEAR_P, DI_GEAR_R, DI_GEAR_N, DI_GEAR_D
  IGNITION_ON_VALUES = {2, 3, 4}  # R, N, D; P turns ignition off since init_tests leaves the seatbelt unlatched
  IGNITION_COUNTER_MOD = 16

  def _ignition_msg(self, value, counter=None, bus=0):
    return self.packer.make_can_msg_safety("DI_systemStatus", bus, {"DI_systemStatusCounter": counter, "DI_gear": value})

  def _gear_msg(self, counter, gear):
    return self._ignition_msg(gear, counter)

  def _ui_msg(self, counter, buckled, door_open, bus=0):
    return self.packer.make_can_msg_safety("UI_warning", bus,
                                           {"UI_warningCounter": counter,
                                            "buckleStatus": 1 if buckled else 0,
                                            "anyDoorOpen": 1 if door_open else 0})

  def _park_ignition(self, *ui_msgs) -> bool:
    # ignition in Park after D, with the seatbelt and door state that the UI_warning msgs leave behind
    for msg in ui_msgs:
      self.safety.ignition_can_hook(msg)
    self._send_first(4, 0)
    self.assertTrue(self._send(4, 1))
    return self._send(1, 2)

  def test_ignition_held_on_invalid_gear(self):
    # DI_GEAR_INVALID (0), the undefined 5 and 6 and DI_GEAR_SNA (7) are read, but hold ignition where it was
    for prev, value in itertools.product((self._on, self._off), (0, 5, 6, 7)):
      self.safety.init_tests()
      self._send_first(prev, 0)
      ignition = self._send(prev, 1)
      self.assertEqual(prev in self.IGNITION_ON_VALUES, ignition)
      self.assertEqual(ignition, self._send(value, 2), (prev, value))
      self.assertEqual(ignition, self._send(value, 3), (prev, value))

  def test_ui_warning_first_msg_not_read(self):
    # like the ignition msgs, the first UI_warning after init has no counter to follow
    for counter in range(16):
      self.safety.init_tests()
      self.assertFalse(self._park_ignition(self._ui_msg(counter, True, False)), counter)

  def test_ui_warning_counter_wrap(self):
    for counter in range(16):
      self.safety.init_tests()
      self.assertTrue(self._park_ignition(self._ui_msg(counter, False, False), self._ui_msg((counter + 1) % 16, True, False)), counter)

  def test_ui_warning_counter_skipped(self):
    # a skipped or repeated UI_warning counter is not read, and the next consecutive one is
    for counter in range(16):
      latched = (self._ui_msg(counter, True, False), self._ui_msg((counter + 1) % 16, True, False))
      skipped = self._ui_msg((counter + 3) % 16, False, False)
      self.safety.init_tests()
      self.assertTrue(self._park_ignition(*latched, skipped, skipped), counter)
      self.safety.init_tests()
      self.assertFalse(self._park_ignition(*latched, skipped, self._ui_msg((counter + 4) % 16, False, False)), counter)

  def test_ui_warning_init_resets(self):
    # init_tests forgets the latched seatbelt and the previous UI_warning counter
    self.safety.ignition_can_hook(self._ui_msg(0, True, False))
    self.safety.ignition_can_hook(self._ui_msg(1, True, False))
    self.safety.init_tests()
    self.assertFalse(self._park_ignition())
    self.safety.init_tests()
    self.safety.ignition_can_hook(self._ui_msg(0, True, False))
    self.safety.init_tests()
    self.assertFalse(self._park_ignition(self._ui_msg(1, True, False)))

  def test_ui_warning_wrong_bus_or_length(self):
    # a UI_warning on another bus or with another length is ignored, and doesn't advance the previous counter
    for bus, length_delta in ((1, 0), (2, 0), (3, 0), (0, -1), (0, 1)):
      wrong = self._ui_msg(1, True, False, bus=bus)
      if length_delta:
        wrong = libsafety_py.make_CANPacket(wrong[0].addr, wrong[0].bus, bytes(wrong[0].data[0:7 + length_delta]))
      self.safety.init_tests()
      self.assertFalse(self._park_ignition(self._ui_msg(0, True, False), wrong), (bus, length_delta))
      self.safety.init_tests()
      self.assertTrue(self._park_ignition(self._ui_msg(0, True, False), wrong, self._ui_msg(1, True, False)), (bus, length_delta))

  def test_ignition_off_park_seatbelt_latched_door_closed(self):
    self.safety.ignition_can_hook(self._ui_msg(0, True, False))
    self.safety.ignition_can_hook(self._ui_msg(1, True, False))
    self.safety.ignition_can_hook(self._gear_msg(2, 4))
    self.safety.ignition_can_hook(self._gear_msg(3, 4))
    self.assertTrue(self.safety.get_ignition_can())
    self.safety.ignition_can_hook(self._gear_msg(4, 1))
    self.safety.ignition_can_hook(self._gear_msg(5, 1))
    self.assertTrue(self.safety.get_ignition_can())

  def test_ignition_off_park_unlatched(self):
    self.safety.ignition_can_hook(self._gear_msg(0, 4))
    self.safety.ignition_can_hook(self._gear_msg(1, 4))
    self.assertTrue(self.safety.get_ignition_can())
    self.safety.ignition_can_hook(self._ui_msg(2, False, False))
    self.safety.ignition_can_hook(self._ui_msg(3, False, False))
    self.safety.ignition_can_hook(self._gear_msg(4, 1))
    self.safety.ignition_can_hook(self._gear_msg(5, 1))
    self.assertFalse(self.safety.get_ignition_can())

  def test_ignition_off_park_door_open(self):
    self.safety.ignition_can_hook(self._gear_msg(0, 4))
    self.safety.ignition_can_hook(self._gear_msg(1, 4))
    self.assertTrue(self.safety.get_ignition_can())
    self.safety.ignition_can_hook(self._ui_msg(2, True, True))
    self.safety.ignition_can_hook(self._ui_msg(3, True, True))
    self.safety.ignition_can_hook(self._gear_msg(4, 1))
    self.safety.ignition_can_hook(self._gear_msg(5, 1))
    self.assertFalse(self.safety.get_ignition_can())

  def test_ignition_off_park_door_open_unlatched(self):
    self.safety.ignition_can_hook(self._gear_msg(0, 4))
    self.safety.ignition_can_hook(self._gear_msg(1, 4))
    self.assertTrue(self.safety.get_ignition_can())
    self.safety.ignition_can_hook(self._ui_msg(2, False, True))
    self.safety.ignition_can_hook(self._ui_msg(3, False, True))
    self.safety.ignition_can_hook(self._gear_msg(4, 1))
    self.safety.ignition_can_hook(self._gear_msg(5, 1))
    self.assertFalse(self.safety.get_ignition_can())


class TestTeslaWakeOnCan(common.CanIgnitionSafetyTest):
  # 0x221 VCFRONT_vehiclePowerState drives wake_on_can only: the common ignition harness, read through wake_on_can
  DBC = TESLA_DBC
  IGNITION_VALUES = range(4)
  IGNITION_ON_VALUES = {1, 2, 3}  # every state but VEHICLE_POWER_STATE_OFF
  IGNITION_COUNTER_MOD = 16

  def _ignition_msg(self, value, counter=None, bus=0):
    return self.packer.make_can_msg_safety("VCFRONT_LVPowerState", bus,
                                           {"VCFRONT_LVPowerStateCounter": counter, "VCFRONT_vehiclePowerState": value})

  def _ignition(self, msg, read: bool) -> bool:
    # wake_on_can_cnt is panda firmware's wake timeout: each msg read resets it, an ignored one leaves it be
    self.safety.set_wake_on_can_cnt(1234)
    self.safety.ignition_can_hook(msg)
    self.assertEqual(read, self.safety.get_wake_on_can_cnt() == 0, "msg read" if read else "msg ignored")
    self.assertFalse(self.safety.get_ignition_can())
    return self.safety.get_wake_on_can()

  # 0x221 VCFRONT_LVPowerState is decoupled from ignition (now drives wake_on_can only) - regression guard
  def test_lv_power_state_does_not_set_ignition(self):
    self.safety.ignition_can_cnt = 1234
    self.safety.ignition_can_hook(self._ignition_msg(3, 0))  # VEHICLE_POWER_STATE_DRIVE
    self.safety.ignition_can_hook(self._ignition_msg(3, 1))
    self.assertTrue(self.safety.get_wake_on_can())
    self.assertFalse(self.safety.get_ignition_can())
    self.assertEqual(1234, self.safety.ignition_can_cnt)


class TestTeslaVehicleBusSafety(TestTeslaSafetyBase):

  LONGITUDINAL = False

  def setUp(self):
    super().setUp()
    self.safety = libsafety_py.libsafety
    self.packer_adas = CANPackerSafety("tesla_model3_vehicle")
    self._safety_param_sp = TeslaSafetyFlagsSP.HAS_VEHICLE_BUS | TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_3_FINGER
    self.safety.set_current_safety_param_sp(self._safety_param_sp)
    self.safety.set_safety_hooks(CarParams.SafetyModel.tesla, 0)
    self.safety.init_tests()

  @property
  def _all_packers(self):
    return [self.packer, self.packer_adas]

  def _packer_for_addr(self, addr):
    for p in self._all_packers:
      if addr in p.dbc.addr_to_msg:
        return p
    raise KeyError(f"addr {hex(addr)} not in any DBC")

  def _rx_check_msg(self, addr, bus, values=None):
    p = self._packer_for_addr(addr)
    name = p.dbc.addr_to_msg[addr].name
    quality_flags = {sig: valid[0] for sig, valid in self.RX_QUALITY_FLAGS.get(name, {}).items()}
    return p.make_can_msg_safety(addr, bus, {**quality_flags, **(values or {})})

  def _rx_check_builders(self):
    import functools
    cfg = self.safety.safety_a.setup.current_safety_config
    builders = []
    for i in range(cfg.rx_checks_len):
      msgs = [m for m in cfg.rx_checks[i].msg
              if any(m.addr in p.dbc.addr_to_msg for p in self._all_packers)]
      self.assertTrue(msgs, f"RX check {i}: none of its msgs are in {self.DBC} or tesla_model3_vehicle")
      builders += [(i, m, functools.partial(self._rx_check_msg, m.addr, m.bus)) for m in msgs]
    return builders

  def _ignore_frequency_check_msgs(self):
    return [self._lkas_button_msg(False)]

  def test_rx_reads_only_signal_bits(self):
    from opendbc.safety.tests.common import set_value, state_buffer
    for _, m, build in self._rx_check_builders():
      with self.subTest(addr=hex(m.addr), bus=m.bus):
        msg = build()
        dat = bytes(msg[0].data)[:m.len]
        p = self._packer_for_addr(m.addr)
        sigs = p.dbc.addr_to_msg[m.addr].sigs.values()
        signal_bits = bytearray(m.len)
        for sig in sigs:
          set_value(signal_bits, sig, (1 << sig.size) - 1)
        noisy_dat = bytearray(byte | (~mask & 0xFF) for byte, mask in zip(dat, signal_bits, strict=True))
        for sig in sigs:
          if sig.calc_checksum:
            set_value(noisy_dat, sig, sig.calc_checksum(m.addr, sig, noisy_dat))
        states = []
        for frame, fill in ((dat, 0x00), (bytes(noisy_dat), 0xFF)):
          self._reset_safety_hooks()
          self.assertTrue(self._rx(libsafety_py.make_CANPacket(m.addr, m.bus, frame, fill)), f"{fill=:#x}")
          states.append(state_buffer("safety_a")[:])
        self.assertEqual(states[0], states[1])

  def _set_mads_screen_button_config(self, finger_flag):
    # Re-init the Tesla safety mode with the screen-button config threaded over the SP safety param,
    # exactly as pandad does at runtime (current_safety_param_sp). finger_flag None == OFF.
    param_sp = TeslaSafetyFlagsSP.HAS_VEHICLE_BUS
    if finger_flag is not None:
      param_sp |= finger_flag
    self.safety.set_current_safety_param_sp(param_sp)
    self.safety.set_safety_hooks(CarParams.SafetyModel.tesla, 0)
    self.safety.init_tests()

  def _touch_points_msg(self, touch_points):
    return self.packer_adas.make_can_msg_safety("UI_status2", CANBUS.vehicle, {"UI_activeTouchPoints": touch_points})

  def _lkas_button_msg(self, enabled):
    # setUp configures the 3-finger screen button; a "press" lands on 3 touch points.
    return self._touch_points_msg(3 if enabled else 0)

  def _gesture_grants_lateral(self, touch_points):
    # MADS enabled; one gesture: armed (0) -> land on `touch_points` -> fingers lifted (0).
    self.safety.set_mads_params(True, False, False)
    self.safety.set_controls_allowed_lateral(False)
    self.safety.set_controls_requested_lateral(False)
    self.safety.set_mads_button_press(-1)
    self._rx(self._touch_points_msg(0))
    self._rx(self._touch_points_msg(touch_points))
    self._rx(self._touch_points_msg(0))
    return self.safety.get_controls_allowed_lateral()

  def test_mads_screen_button_finger_count_ge_match(self):
    """VTB DIVERGENCE from upstream: the received touch-point count must REACH the configured count
    (`>=`), not equal it. Upstream ships this same matrix asserting `actual == config_count`; that
    exact match is the storm bug -- UI_activeTouchPoints is noisy and skips integer values, so it
    misses genuine N-finger presses while openpilot's carstate_ext (which matches `>= N`) goes
    MADS-active, and the two desync -> controlsMismatchLateral. Live-confirmed on-car 2026-06-25.

    This test is deliberately NOT named test_mads_screen_button_finger_count_match: if a future sync
    re-introduces upstream's `==` version, it lands alongside this one and goes red instead of
    silently reverting the fix. See notes/vtb-mads-screenbutton-reconciliation.md."""
    configs = [
      (TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_3_FINGER, 3),
      (TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_4_FINGER, 4),
      (TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_5_FINGER, 5),
    ]
    for config_flag, config_count in configs:
      for actual in (0, 3, 4, 5):
        with self.subTest(configured=config_count, actual=actual):
          self._set_mads_screen_button_config(config_flag)
          self._rx(self._touch_points_msg(actual))
          expected = 1 if actual >= config_count else 0  # PRESSED vs NOT_PRESSED
          self.assertEqual(expected, self.safety.get_mads_button_press())

  def test_mads_screen_button_overshoot_pressed(self):
    """Explicit `>=` lock-in: configured 4 reads PRESSED at 4 AND at every higher touch count, and
    NOT_PRESSED below 4. A capacitive tap regularly overshoots its target count; upstream's `==`
    would drop those presses and desync the panda from openpilot."""
    self._set_mads_screen_button_config(TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_4_FINGER)
    for actual in (4, 5, 6, 7):
      with self.subTest(actual=actual, expected="PRESSED"):
        self._rx(self._touch_points_msg(actual))
        self.assertEqual(1, self.safety.get_mads_button_press())
    for actual in (0, 1, 2, 3):
      with self.subTest(actual=actual, expected="NOT_PRESSED"):
        self._rx(self._touch_points_msg(actual))
        self.assertEqual(0, self.safety.get_mads_button_press())

  def test_mads_screen_button_disabled(self):
    """With no finger-count flag set, touch messages must not change the MADS button state from UNAVAILABLE."""
    self._set_mads_screen_button_config(None)
    for actual in (0, 3, 4, 5):
      with self.subTest(actual=actual):
        self._rx(self._touch_points_msg(actual))
        self.assertEqual(-1, self.safety.get_mads_button_press())  # UNAVAILABLE

  def test_mads_button_finger_count(self):
    """The panda grants the MADS button when active touch points reach the configured count using
    `>=` (matching openpilot's carstate_ext gesture), threaded via current_safety_param_sp -- NOT an
    exact `== 3`. The exact match desynced on the noisy, value-skipping touch signal (a tap can jump
    straight past its target) while openpilot went MADS-active -> the controlsMismatchLateral storm.
    Parametrized over every configured count {3,4,5} and every touch count 0..6."""
    cases = [
      (3, TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_3_FINGER),
      (4, TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_4_FINGER),
      (5, TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_5_FINGER),
    ]
    for n, param_bit in cases:
      self._set_mads_screen_button_config(param_bit)
      for touch_points in range(7):
        with self.subTest(fingers=n, touch_points=touch_points):
          self.assertEqual(touch_points >= n, self._gesture_grants_lateral(touch_points),
                           f"fingers={n} touch={touch_points}: expected grant={touch_points >= n}")

  def test_mads_button_storm_regression(self):
    """Real storm vector from an on-device route (menu set to 3 fingers): the
    "3-finger" taps registered on the capacitive screen as 4-5 touch points and never as exactly 3
    (seg 2's touch counts were only {4, 5}). openpilot fired on `>= 3` and went MADS-active, but the
    old exact `== 3` never matched -> controlsMismatchLateral ("TAKE CONTROL") 2.0s after each engage.
    With `>= 3` the 0 -> 5 jump grants cleanly; a tap that only reaches 2 still does not grant."""
    self._set_mads_screen_button_config(TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_3_FINGER)
    self.assertTrue(self._gesture_grants_lateral(5),
                    "0->5 touch jump must grant lateral with >= N (regression: old == 3 failed)")
    self.assertFalse(self._gesture_grants_lateral(2),
                     "a tap reaching only 2 points must not grant lateral at N=3")


class TestTeslaVehicleBusTiltSafety(TestTeslaVehicleBusSafety):
  """VTB: a right scroll-wheel tilt mapped to MADS is a MADS button source (VCLEFT_switchStatus 0x3C2, mux 1, on the
  vehicle bus). The screen button is Off and _lkas_button_msg is the tilt, so the whole MADS suite runs against it, and
  the inherited screen button tests run with the tilt mapped too: adding the tilt source changes nothing for the screen.
  The panda must see an edge wherever openpilot's carstate_ext raises one, see opendbc/sunnypilot/car/tesla/carstate_ext.py"""

  # VCLEFT_swcRightTiltLeft / _swcRightTiltRight values. A released tilt is OFF: frames built on SNA (0, the packer's
  # default) would let a test pass on a panda that never reads the switch
  SNA, OFF, ON, FAULT = 0, 1, 2, 3
  TILT_FLAGS = {"left": TeslaSafetyFlagsSP.MADS_TILT_LEFT, "right": TeslaSafetyFlagsSP.MADS_TILT_RIGHT}
  COMMON_RX_ADDRS = [0x2b9, 0x488, 0x257, 0x155, 0x370, 0x118, 0x145, 0x286, 0x311]

  # signal values of the 0x3C2 frame _rx_check_msg builds by default, see test_rx_reads_only_signal_bits
  _swc_rx_check_values: dict | None = None

  def setUp(self):
    super().setUp()
    self._set_param_sp(self._tilt_param_sp(("right",)))

  def _switch_status_msg(self, left=OFF, right=OFF, mux=1):
    # the packer ignores the mux: in a mux 0 frame these bits are VCLEFT_frontSeatTrackBack / _frontSeatTrackForward
    values = {"VCLEFT_switchStatusIndex": mux, "VCLEFT_swcRightTiltLeft": left, "VCLEFT_swcRightTiltRight": right}
    return self.packer_adas.make_can_msg_safety("VCLEFT_switchStatus", CANBUS.vehicle, values)

  def _lkas_button_msg(self, enabled):
    return self._switch_status_msg(right=self.ON if enabled else self.OFF)

  def _ignore_frequency_check_msgs(self):
    return [self._touch_points_msg(0)]  # 0x3C2 is checked at its real rate

  def _set_param_sp(self, param_sp):
    self._safety_param_sp = param_sp
    self._reset_safety_hooks()
    self.safety.init_tests()

  def _set_mads_screen_button_config(self, finger_flag):
    # the inherited screen button tests, with the tilt mapped too
    self._set_param_sp(self._tilt_param_sp(("right",), finger_flag or 0))

  def _tilt_param_sp(self, clicks, extra=0):
    param_sp = TeslaSafetyFlagsSP.HAS_VEHICLE_BUS | extra
    for click in clicks:
      param_sp |= self.TILT_FLAGS[click]
    return param_sp

  def _rx_check_addrs(self):
    cfg = self.safety.safety_a.setup.current_safety_config
    return [cfg.rx_checks[i].msg[0].addr for i in range(cfg.rx_checks_len)]

  def _mads_button_rising_edges(self, msgs):
    """Receives each msg in order, returning how many MADS button rising edges the panda saw"""
    edges = 0
    for msg in msgs:
      self.assertTrue(self._rx(msg))
      edges += self.safety.safety_a.state.m_mads_state.mads_button.transition == 1  # MADS_EDGE_RISING
    return edges

  def _rx_check_msg(self, addr, bus, values=None):
    if addr == 0x3C2 and values is None:
      values = self._swc_rx_check_values
    return super()._rx_check_msg(addr, bus, values)

  def test_rx_reads_only_signal_bits(self):
    # the packer's default 0x3C2 frame is mux 0, which the tilt never reads. So also mux 1 frames, which it reads,
    # pressed or not, and mux 2 ones. With each click mapped, and with the screen button on too
    tilts = ((self.OFF, self.OFF), (self.ON, self.OFF), (self.OFF, self.ON), (self.ON, self.ON), (self.FAULT, self.SNA))
    swc_values = [None, *({"VCLEFT_switchStatusIndex": mux, "VCLEFT_swcRightTiltLeft": left, "VCLEFT_swcRightTiltRight": right}
                          for mux in (1, 2) for left, right in tilts)]
    param_sps = (self._tilt_param_sp(("right",)), self._tilt_param_sp(("left",)),
                 self._tilt_param_sp(("left", "right"), TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_3_FINGER))
    for param_sp, swc in itertools.product(param_sps, swc_values):
      with self.subTest(param_sp=hex(param_sp), swc=swc):
        self._swc_rx_check_values = swc
        self._set_param_sp(param_sp)
        super().test_rx_reads_only_signal_bits()
    self._swc_rx_check_values = None

  def test_rx_checks_per_param_sp(self):
    """0x3C2 is RX checked exactly when the vehicle bus is there and a tilt is mapped to MADS. Every other config keeps
    its RX table: the same static array as before the tilt existed"""
    self._set_param_sp(0)
    plain = self.safety.safety_a.setup.current_safety_config.rx_checks
    self.assertEqual(self.COMMON_RX_ADDRS, self._rx_check_addrs())
    self._set_param_sp(TeslaSafetyFlagsSP.HAS_VEHICLE_BUS)
    vehicle_bus = self.safety.safety_a.setup.current_safety_config.rx_checks
    self.assertEqual(self.COMMON_RX_ADDRS + [0x3DF], self._rx_check_addrs())

    screens = (0, TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_3_FINGER, TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_4_FINGER,
               TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_5_FINGER)
    for has_vehicle_bus, screen, clicks in itertools.product((False, True), screens, ((), ("left",), ("right",), ("left", "right"))):
      with self.subTest(has_vehicle_bus=has_vehicle_bus, screen=screen, clicks=clicks):
        param_sp = self._tilt_param_sp(clicks, screen)
        if not has_vehicle_bus:
          param_sp &= ~TeslaSafetyFlagsSP.HAS_VEHICLE_BUS
        self._set_param_sp(param_sp)
        setup = self.safety.safety_a.setup
        self.assertEqual(has_vehicle_bus and "left" in clicks, setup.tesla_mads_tilt_left)
        self.assertEqual(has_vehicle_bus and "right" in clicks, setup.tesla_mads_tilt_right)
        cfg = setup.current_safety_config
        if has_vehicle_bus and clicks:
          self.assertEqual(self.COMMON_RX_ADDRS + [0x3DF, 0x3C2], self._rx_check_addrs())
          swc = cfg.rx_checks[cfg.rx_checks_len - 1].msg
          self.assertEqual((0x3C2, CANBUS.vehicle, 8, 20), (swc[0].addr, swc[0].bus, swc[0].len, swc[0].frequency))
          self.assertTrue(swc[0].ignore_checksum and swc[0].ignore_counter and swc[0].ignore_quality_flag)
          self.assertFalse(swc[0].ignore_frequency_check)  # a gap over 1 s lags, see test_tilt_lag_exits_controls
          self.assertEqual((0, 0), (swc[1].addr, swc[2].addr))
        else:
          self.assertEqual(vehicle_bus if has_vehicle_bus else plain, cfg.rx_checks)

  def test_tilt_value_matrix(self):
    """The tilt level is set by every mux 1 frame: ON (2) on a click mapped to MADS. SNA, OFF and FAULT read as
    released, and an unmapped click is ignored"""
    for clicks in (("left",), ("right",), ("left", "right")):
      self._set_param_sp(self._tilt_param_sp(clicks))
      for left, right in itertools.product((self.SNA, self.OFF, self.ON, self.FAULT), repeat=2):
        with self.subTest(clicks=clicks, left=left, right=right):
          self.assertTrue(self._rx(self._switch_status_msg(left, right)))
          pressed = (left == self.ON and "left" in clicks) or (right == self.ON and "right" in clicks)
          self.assertEqual(pressed, self.safety.safety_a.state.tesla_mads_tilt_pressed)
          self.assertEqual(int(pressed), self.safety.get_mads_button_press())

  def test_tilt_reads_only_its_bits(self):
    """VCLEFT_switchStatusIndex is data[0] bits 0-1, the right wheel's tilts data[1] bits 0-3. The other mux 1
    switches (left wheel, right wheel press, scroll ticks, windows) fill the rest: whatever they hold, the level follows
    the tilt bits alone"""
    self._set_param_sp(self._tilt_param_sp(("left", "right")))
    for other, left, right in itertools.product((0x00, 0xFF), range(4), range(4)):
      with self.subTest(other=hex(other), left=left, right=right):
        dat = bytearray([other] * 8)
        dat[0] = (other & 0xFC) | 1
        dat[1] = (other & 0xF0) | (right << 2) | left
        self.assertTrue(self._rx(libsafety_py.make_CANPacket(0x3C2, CANBUS.vehicle, bytes(dat))))
        self.assertEqual(self.ON in (left, right), self.safety.safety_a.state.tesla_mads_tilt_pressed)

  def test_tilt_ignored_outside_mux_1(self):
    """Mux 0 reuses the tilt bits for the seat track switches, and mux 2 holds none: no frame but a mux 1 one moves the
    tilt level, so moving the seat neither presses nor releases the tilt"""
    self._set_param_sp(self._tilt_param_sp(("left", "right")))
    for mux in (0, 2, 3):
      with self.subTest(mux=mux):
        self._reset_safety_hooks()
        for left, right in ((self.ON, self.OFF), (self.OFF, self.ON), (self.ON, self.ON)):
          self.assertTrue(self._rx(self._switch_status_msg(left, right, mux=mux)))
          self.assertEqual(-1, self.safety.get_mads_button_press())  # UNAVAILABLE until the first mux 1 frame
        for held in (True, False):
          self._rx(self._switch_status_msg(right=self.ON if held else self.OFF))
          for left, right in ((self.OFF, self.OFF), (self.ON, self.ON), (self.SNA, self.SNA)):
            self.assertTrue(self._rx(self._switch_status_msg(left, right, mux=mux)))
            self.assertEqual(held, self.safety.safety_a.state.tesla_mads_tilt_pressed)
            self.assertEqual(int(held), self.safety.get_mads_button_press())

  def test_unmapped_click_never_grants(self):
    """Only the right click is mapped to MADS: tilting left never grants lateral, tilting right does"""
    self.safety.set_mads_params(True, False, False)
    for _ in range(3):
      self._rx(self._switch_status_msg(left=self.ON))
      self._rx(self._switch_status_msg())
    self.assertFalse(self.safety.get_controls_allowed_lateral())
    self._rx(self._switch_status_msg(right=self.ON))
    self.assertTrue(self.safety.get_controls_allowed_lateral())

  def test_tilt_needs_vehicle_bus(self):
    """The tilt is read from the vehicle bus. Without HAS_VEHICLE_BUS the tilt bits change nothing: 0x3C2 is not RX
    checked, so the rx hook never sees it, and with no other source the MADS button stays UNAVAILABLE"""
    for clicks in (("left",), ("right",), ("left", "right")):
      with self.subTest(clicks=clicks):
        self._set_param_sp(self._tilt_param_sp(clicks) & ~TeslaSafetyFlagsSP.HAS_VEHICLE_BUS)
        self.assertEqual(self.COMMON_RX_ADDRS, self._rx_check_addrs())
        self.safety.set_mads_params(True, False, False)
        for left, right in ((self.OFF, self.OFF), (self.ON, self.ON), (self.OFF, self.OFF)):
          self._rx(self._switch_status_msg(left, right))
          self.assertEqual(-1, self.safety.get_mads_button_press())
        self.assertFalse(self.safety.get_controls_allowed_lateral())

  def test_no_tilt_mapped_leaves_button_unavailable(self):
    """The vehicle bus without a tilt mapped (screen Off, or a tilt left to Personality): 0x3C2 is not RX checked and
    the MADS button stays UNAVAILABLE"""
    self._set_param_sp(TeslaSafetyFlagsSP.HAS_VEHICLE_BUS)
    for msg in (self._switch_status_msg(self.ON, self.ON), self._switch_status_msg(), self._touch_points_msg(5)):
      self._rx(msg)
      self.assertEqual(-1, self.safety.get_mads_button_press())

  def test_tilt_lag_exits_controls(self):
    """0x3C2 is a 20 Hz RX check: missing for over 1 s, the panda exits controls, longitudinal and lateral. Not a
    duplicate of the common test_rx_lagging, which covers this check too but asserts only controls_allowed: this test's
    value is the controls_allowed_lateral assertion (the lag must also exit MADS lateral control)"""
    stale = self._rx_check_addrs().index(0x3C2)
    for age, allowed in ((1000000, True), (1000001, False)):
      with self.subTest(age=age):
        self._reset_safety_hooks()
        self.safety.set_mads_params(True, False, False)
        self.safety.set_timer(2000000)
        self.safety.set_rx_checks_received(stale, age)
        self.safety.set_controls_allowed(True)
        self.safety.set_controls_allowed_lateral(True)
        self.safety.safety_tick()
        self.assertEqual(allowed, self.safety.get_controls_allowed())
        self.assertEqual(allowed, self.safety.get_controls_allowed_lateral())

  def test_both_clicks_one_level(self):
    """Both clicks mapped to MADS make ONE level, their OR: going from one click straight to the other with no OFF
    frame between is no new edge. carstate_ext edge-detects the same OR, else openpilot would toggle MADS on an edge
    the panda never saw"""
    self._set_param_sp(self._tilt_param_sp(("left", "right")))
    off, left, right, both = (self._switch_status_msg(*tilts) for tilts in
                              ((self.OFF, self.OFF), (self.ON, self.OFF), (self.OFF, self.ON), (self.ON, self.ON)))
    self.assertEqual(1, self._mads_button_rising_edges([off, left, right, left, both, right, both, left]))
    self.assertEqual(0, self._mads_button_rising_edges([right, left, both]))
    self.assertEqual(2, self._mads_button_rising_edges([off, right, off, off, left]))

  def test_two_sources_or_level(self):
    """With the screen button on too, mads_button_press is the OR of the two levels, in either arrival order"""
    self._set_param_sp(self._tilt_param_sp(("right",), TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_3_FINGER))
    for screen, tilt, screen_first in itertools.product((False, True), repeat=3):
      with self.subTest(screen=screen, tilt=tilt, screen_first=screen_first):
        self._reset_safety_hooks()
        msgs = [self._touch_points_msg(3 if screen else 0), self._switch_status_msg(right=self.ON if tilt else self.OFF)]
        for msg in (msgs if screen_first else msgs[::-1]):
          self.assertTrue(self._rx(msg))
        self.assertEqual(screen, self.safety.safety_a.state.tesla_mads_screen_pressed)
        self.assertEqual(tilt, self.safety.safety_a.state.tesla_mads_tilt_pressed)
        self.assertEqual(int(screen or tilt), self.safety.get_mads_button_press())

  def test_two_sources_held_screen_one_edge(self):
    """Fingers held on the screen (0x3DF, 2 Hz) across 0x3C2 frames (20 Hz) reporting the tilt released make ONE
    rising edge. If each message overwrote the other's level, every 0x3DF frame would be a new press"""
    self._set_param_sp(self._tilt_param_sp(("right",), TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_3_FINGER))
    released, held, tilt_off = self._touch_points_msg(0), self._touch_points_msg(3), self._switch_status_msg()
    msgs = [released, tilt_off, held, tilt_off, tilt_off, held, tilt_off, held, tilt_off, released, tilt_off]
    self.assertEqual(1, self._mads_button_rising_edges(msgs))
    self.assertEqual(0, self.safety.get_mads_button_press())

  def test_two_sources_held_tilt_one_edge(self):
    """A tilt held across 0x3DF frames reporting no fingers on the screen is ONE rising edge"""
    self._set_param_sp(self._tilt_param_sp(("right",), TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_3_FINGER))
    released, tilt_on, tilt_off = self._touch_points_msg(0), self._switch_status_msg(right=self.ON), self._switch_status_msg()
    msgs = [tilt_off, released, tilt_on, released, tilt_on, tilt_on, released, tilt_on, tilt_off, released]
    self.assertEqual(1, self._mads_button_rising_edges(msgs))
    self.assertEqual(0, self.safety.get_mads_button_press())

  def test_two_sources_overlap_one_edge(self):
    """While one source holds the level, a press of the other is no new edge (carstate_ext suppresses that event too):
    screen, then tilt, then the screen released, then the tilt released is one press, and so is the reverse"""
    self._set_param_sp(self._tilt_param_sp(("right",), TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_3_FINGER))
    screen_off, screen_on = self._touch_points_msg(0), self._touch_points_msg(3)
    tilt_off, tilt_on = self._switch_status_msg(), self._switch_status_msg(right=self.ON)
    for screen_first, msgs in ((True, [screen_off, tilt_off, screen_on, tilt_on, screen_off, tilt_off]),
                               (False, [screen_off, tilt_off, tilt_on, screen_on, tilt_off, screen_off])):
      with self.subTest(screen_first=screen_first):
        self._reset_safety_hooks()
        self.assertEqual(1, self._mads_button_rising_edges(msgs[:3]))
        self.assertEqual(0, self._mads_button_rising_edges(msgs[3:5]))
        self.assertEqual(1, self.safety.get_mads_button_press())
        self.assertEqual(0, self._mads_button_rising_edges(msgs[5:]))
        self.assertEqual(0, self.safety.get_mads_button_press())


if __name__ == "__main__":
  unittest.main()
