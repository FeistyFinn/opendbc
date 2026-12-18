"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

VTB: gas pressed on both sides of the cross-layer lockstep, fed the SAME frames. openpilot (opendbc/car/tesla/carstate.py)
and the panda (opendbc/safety/modes/tesla.h, here through libsafety) must both read the pedal position, DI_systemStatus
(0x118) DI_accelPedalPos > 0, as upstream does. The panda reads 0x118 only while it is in the RX checks, in every Tesla
RX table.

Both sides once read DI_speed (0x257) bit 34, DI_accelPedalPressed, instead. On a Model 3 that bit latches with the pedal
at zero travel (for two minutes at a time), and the car itself never overrode cruise without pedal travel. Under openpilot
longitudinal the phantom froze the long PID integrator in a fake gas override, reset the +accel ExcessiveActuation
counter, and let a brake tap end MADS (both pedals pressed). DI_accelPedalPressed stays in the DBC: only the gas tests
read it, to set bit 34, and each asserts the bit on the frame it builds (the packer drops an unknown signal silently).
"""
import itertools
import unittest

from opendbc.can import CANPacker
from opendbc.car import Bus, gen_empty_fingerprint
from opendbc.car.structs import CarParams
from opendbc.car.tesla.carstate import CarState
from opendbc.car.tesla.interface import CarInterface
from opendbc.car.tesla.values import CAR, DBC
from opendbc.safety.tests.common import state_buffer
from opendbc.safety.tests.libsafety import libsafety_py
from opendbc.sunnypilot.car.interfaces import setup_interfaces
from opendbc.sunnypilot.car.tesla.values import ScrollTiltFunction, TeslaSafetyFlagsSP

PARTY_PACKER = CANPacker(DBC[CAR.TESLA_MODEL_3][Bus.party])

# Recorded party bus frames (bus 0) from a Model 3 drive, in arrival order: DI_systemStatus (0x118, 100 Hz) and DI_speed
# (0x257, 50 Hz), whole (both carry a checksum). DI_speed bit 34 is set in every frame of all three windows.
# DI_accelPedalPos (0x118 byte 4) is 0 throughout: the phantom
PHANTOM = [
  (0x118, bytes.fromhex("366c950000c85400")),
  (0x118, bytes.fromhex("376d950000c85400")),
  (0x257, bytes.fromhex("71bf411cfcdf2001")),
  (0x118, bytes.fromhex("486e950000c86400")),
  (0x118, bytes.fromhex("596f950000c87400")),
  (0x257, bytes.fromhex("62b0411cfcdf2001")),
  (0x118, bytes.fromhex("5a60950000c88400")),
  (0x118, bytes.fromhex("5b61950000c88400")),
  (0x257, bytes.fromhex("63b1411cfcdf2001")),
  (0x118, bytes.fromhex("6c62950000c89400")),
  (0x118, bytes.fromhex("7d63950000c8a400")),
  (0x257, bytes.fromhex("64b2411cfcdf2001")),
  (0x118, bytes.fromhex("8e64950000c8b400")),
  (0x118, bytes.fromhex("af65950000c8d400")),
  (0x257, bytes.fromhex("65b3411cfcdf2001")),
  (0x118, bytes.fromhex("a066950000c8c400")),
  (0x118, bytes.fromhex("8167950000c8a400")),
  (0x257, bytes.fromhex("66b4411cfcdf2001")),
  (0x118, bytes.fromhex("b268950000c8d400")),
  (0x118, bytes.fromhex("b369950000c8d400")),
  (0x257, bytes.fromhex("67b5411cfcdf2001")),
  (0x118, bytes.fromhex("946a950000c8b400")),
  (0x118, bytes.fromhex("856b950000c8a400")),
  (0x257, bytes.fromhex("68b6411cfcdf2001")),
  (0x118, bytes.fromhex("766c950000c89400")),
  (0x118, bytes.fromhex("876d950000c8a400")),
  (0x257, bytes.fromhex("69b7411cfcdf2001")),
  (0x118, bytes.fromhex("a86e950000c8c400")),
  (0x118, bytes.fromhex("b96f950000c8d400")),
  (0x257, bytes.fromhex("6ab8411cfcdf2001")),
]
# a real press: DI_accelPedalPos 0, then rising from 2 (0.8 %)
PRESS = [
  (0x118, bytes.fromhex("f26d950000c810ff")),
  (0x257, bytes.fromhex("ec0f421c04002101")),
  (0x118, bytes.fromhex("e36e950000c800ff")),
  (0x118, bytes.fromhex("c36f950000c8e0fe")),
  (0x257, bytes.fromhex("dd00421c04002101")),
  (0x118, bytes.fromhex("7460950000c8a0fe")),
  (0x118, bytes.fromhex("2561950000c850fe")),
  (0x257, bytes.fromhex("de01421c04002101")),
  (0x118, bytes.fromhex("e662950000c810fe")),
  (0x118, bytes.fromhex("d763950000c800fe")),
  (0x257, bytes.fromhex("c5f2411c04f82001")),
  (0x118, bytes.fromhex("c764950000c8f0fd")),
  (0x118, bytes.fromhex("ca65950002c8f0fd")),
  (0x257, bytes.fromhex("c6f3411c04f82001")),
  (0x118, bytes.fromhex("bc66950003c8e0fd")),
  (0x118, bytes.fromhex("ad67950003c8d0fd")),
  (0x257, bytes.fromhex("c7f4411c04f82001")),
  (0x118, bytes.fromhex("e168950005c800fe")),
  (0x118, bytes.fromhex("0369950006c820fe")),
  (0x257, bytes.fromhex("c8f5411c04f82001")),
  (0x118, bytes.fromhex("166a950008c830fe")),
  (0x118, bytes.fromhex("e86b950009c800fe")),
  (0x257, bytes.fromhex("b1e6411c04f02001")),
  (0x118, bytes.fromhex("8a6c95000bc8a0fd")),
]
# the release of a real press: DI_accelPedalPos falling to 0
RELEASE = [
  (0x118, bytes.fromhex("b36895000cc8d0f9")),
  (0x118, bytes.fromhex("c36995000bc8e0f9")),
  (0x257, bytes.fromhex("6f6536131c301b01")),
  (0x118, bytes.fromhex("d36a95000ac8f0f9")),
  (0x118, bytes.fromhex("e36b950008c800fa")),
  (0x257, bytes.fromhex("585636131c281b01")),
  (0x118, bytes.fromhex("d26c950007c8f0f9")),
  (0x118, bytes.fromhex("f26d950005c810fa")),
  (0x257, bytes.fromhex("414736131c201b01")),
  (0x118, bytes.fromhex("016e950003c820fa")),
  (0x118, bytes.fromhex("106f950001c830fa")),
  (0x257, bytes.fromhex("2a3836131c181b01")),
  (0x118, bytes.fromhex("0060950000c830fa")),
  (0x118, bytes.fromhex("2161950000c850fa")),
  (0x257, bytes.fromhex("132936131c101b01")),
  (0x118, bytes.fromhex("1262950000c840fa")),
  (0x118, bytes.fromhex("f363950000c820fa")),
  (0x257, bytes.fromhex("fc1a36131c081b01")),
  (0x118, bytes.fromhex("a364950000c8d0f9")),
  (0x118, bytes.fromhex("6465950000c890f9")),
  (0x257, bytes.fromhex("fd1b36131c081b01")),
  (0x118, bytes.fromhex("2566950000c850f9")),
  (0x118, bytes.fromhex("1667950000c840f9")),
  (0x257, bytes.fromhex("fe1c36131c081b01")),
]
RECORDED = {"PHANTOM": PHANTOM, "PRESS": PRESS, "RELEASE": RELEASE}

# the car starts with each Tesla RX table: plain, the vehicle bus, and the vehicle bus with a scroll-wheel tilt on MADS
CAR_STARTS = {
  "plain": ((), 0),
  "vehicle bus": ((0x3DF,), TeslaSafetyFlagsSP.HAS_VEHICLE_BUS),
  "tilt on MADS": ((0x3DF, 0x3C2), TeslaSafetyFlagsSP.HAS_VEHICLE_BUS | TeslaSafetyFlagsSP.MADS_TILT_RIGHT),
}


def pedal_pressed_bit(dat: bytes) -> bool:
  return bool((dat[4] >> 2) & 1)  # DI_speed bit 34


class GasLockstep:
  """One car start, both sides: the panda set up with its safety params as pandad does, and openpilot reading the car
  start's CANParsers through the whole Tesla CarState. Each frame is one update: the panda gets it, then openpilot"""

  def __init__(self, vehicle_bus_addrs: tuple[int, ...]):
    fingerprint = gen_empty_fingerprint()
    for addr in vehicle_bus_addrs:
      fingerprint[1][addr] = 8
    CP = CarInterface.get_params(CAR.TESLA_MODEL_3, fingerprint, [], False, False, False)
    CP_SP = CarInterface.get_params_sp(CP, CAR.TESLA_MODEL_3, fingerprint, [], False, False, False)
    setup_interfaces(CarInterface, CP, CP_SP, [{"TeslaRightScrollTiltRight": str(ScrollTiltFunction.MADS)}])
    self.safety_param_sp = CP_SP.safetyParam
    self.safety = libsafety_py.libsafety
    self.safety.set_current_safety_param_sp(CP_SP.safetyParam)
    assert self.safety.set_safety_hooks(CarParams.SafetyModel.tesla, CP.safetyConfigs[0].safetyParam) == 0
    self.safety.init_tests()  # zeroes current_safety_param_sp, as in every safety test: tesla_init has read it already
    self.parsers = CarState.get_can_parsers(CP, CP_SP)
    self.CS = CarState(CP, CP_SP)
    self.t = 0
    # card reads its CarState from its first update on, and a parser reads only the msgs a read has registered
    self.CS.update(self.parsers)

  def update(self, addr: int, dat: bytes) -> tuple[bool, bool]:
    """-> (the panda's gas pressed, openpilot's gasPressed) after this frame"""
    assert self.safety.safety_rx_hook(libsafety_py.make_CANPacket(addr, 0, dat)), f"{addr:#x} {dat.hex()} failed RX"
    self.t += 10_000_000
    for parser in self.parsers.values():
      parser.update([(self.t, [(addr, dat, 0)])])
    ret, _ = self.CS.update(self.parsers)
    return self.safety.get_gas_pressed_prev(), ret.gasPressed

  def rx_checked(self, addr: int) -> bool:
    cfg = self.safety.safety_a.setup.current_safety_config
    return any(cfg.rx_checks[i].msg[0].addr == addr for i in range(cfg.rx_checks_len))


class TestGasPressedLockstep(unittest.TestCase):
  def setUp(self):
    # libsafety is one process-global panda, reused by the next test in this worker
    self.addCleanup(libsafety_py.libsafety.init_tests)
    self.addCleanup(libsafety_py.libsafety.set_current_safety_param_sp, 0)

  def tearDown(self):
    # as common.SafetyTestBase: no redundancy fault, and the two copies of the safety state still agree byte for byte
    self.assertFalse(libsafety_py.libsafety.safety_redundancy_fault)
    self.assertEqual(state_buffer("safety_a")[:], state_buffer("safety_b")[:])

  def test_car_starts_cover_every_rx_table(self):
    for name, (vehicle_bus_addrs, safety_param_sp) in CAR_STARTS.items():
      with self.subTest(car_start=name):
        car = GasLockstep(vehicle_bus_addrs)
        self.assertEqual(safety_param_sp, car.safety_param_sp)
        self.assertTrue(car.rx_checked(0x118), "the panda reads DI_systemStatus only while it is RX checked")

  def test_recorded_frames(self):
    """The recorded windows: both sides read pressed exactly while DI_accelPedalPos > 0, whatever DI_speed bit 34 holds"""
    for (name, frames), car_start in itertools.product(RECORDED.items(), CAR_STARTS):
      self.assertTrue(all(pedal_pressed_bit(dat) for addr, dat in frames if addr == 0x257), name)
      with self.subTest(window=name, car_start=car_start):
        car = GasLockstep(CAR_STARTS[car_start][0])
        position = 0
        presses = 0
        for k, (addr, dat) in enumerate(frames):
          if addr == 0x118:
            position = dat[4]
          panda, openpilot = car.update(addr, dat)
          self.assertEqual(position > 0, panda, f"panda, frame {k}")
          self.assertEqual(position > 0, openpilot, f"openpilot, frame {k}")
          presses += openpilot
        # the windows hold what they say: no press at all in the phantom, and both states in the press and the release
        self.assertEqual(name != "PHANTOM", 0 < presses < len(frames), name)

  def test_signal_matrix(self):
    """Every DI_speed bit 34 value against DI_accelPedalPos at 0, its lowest steps and its top: both sides read the
    pedal position alone"""
    for car_start, pressed_bit, position in itertools.product(CAR_STARTS, (0, 1), (0, 1, 2, 127, 128, 254, 255)):
      with self.subTest(car_start=car_start, pressed_bit=pressed_bit, position=position):
        car = GasLockstep(CAR_STARTS[car_start][0])
        # a different position first, so neither side can pass by holding a stale value
        for pos in ((0 if position else 1), position):
          _, speed, _ = PARTY_PACKER.make_can_msg("DI_speed", 0, {"DI_accelPedalPressed": pressed_bit})
          _, status, _ = PARTY_PACKER.make_can_msg("DI_systemStatus", 0, {"DI_accelPedalPos": pos * 0.4})
          self.assertEqual(pos, status[4])
          self.assertEqual(bool(pressed_bit), pedal_pressed_bit(speed))
          car.update(0x257, speed)
          panda, openpilot = car.update(0x118, status)
          self.assertEqual((pos > 0, pos > 0), (panda, openpilot))
          # DI_speed after the position changes nothing
          self.assertEqual((pos > 0, pos > 0), car.update(0x257, speed))


if __name__ == "__main__":
  unittest.main()
