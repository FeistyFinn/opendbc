#!/usr/bin/env python3
"""VTB-only Tesla safety tests, kept out of upstream's test_tesla.py: a sync conflict at the end of that file cannot
drop them, and they show as a file of their own in every gate (test.sh, mutation.py and pytest all pick up
test_*.py in this directory).

test_tesla is imported as a module, never `from ... import TestTesla...`: unittest and pytest collect every TestCase in
a module's namespace, so an imported class would run all of its tests a second time here."""
import itertools
import unittest

from opendbc.car.tesla.values import CANBUS
import opendbc.safety.tests.test_tesla as test_tesla
from opendbc.safety.tests.libsafety import libsafety_py

from opendbc.sunnypilot.car.tesla.values import TeslaSafetyFlagsSP


class TestTeslaVehicleBusTiltSafety(test_tesla.TestTeslaVehicleBusSafety):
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
