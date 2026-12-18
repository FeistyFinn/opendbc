"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import itertools
import unittest

from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.tesla.interface import CarInterface
from opendbc.car.tesla.values import CAR
from opendbc.safety.tests.libsafety import libsafety_py
from opendbc.sunnypilot.car.interfaces import _initialize_tesla_mads_screen_button, _initialize_tesla_scroll_tilt, setup_interfaces
from opendbc.sunnypilot.car.tesla.values import MadsScreenButtonType, ScrollTiltFunction, TeslaFlagsSP, TeslaSafetyFlagsSP

TILT_FLAGS = {  # (click, function) -> (CP_SP.flags bit, panda safetyParam bit)
  ("left", ScrollTiltFunction.PERSONALITY): (TeslaFlagsSP.TILT_LEFT_PERSONALITY, 0),
  ("left", ScrollTiltFunction.MADS): (TeslaFlagsSP.TILT_LEFT_MADS, TeslaSafetyFlagsSP.MADS_TILT_LEFT),
  ("right", ScrollTiltFunction.PERSONALITY): (TeslaFlagsSP.TILT_RIGHT_PERSONALITY, 0),
  ("right", ScrollTiltFunction.MADS): (TeslaFlagsSP.TILT_RIGHT_MADS, TeslaSafetyFlagsSP.MADS_TILT_RIGHT),
}
ALL_TILT_FLAGS = TeslaFlagsSP.TILT_LEFT_PERSONALITY | TeslaFlagsSP.TILT_LEFT_MADS | TeslaFlagsSP.TILT_RIGHT_PERSONALITY | TeslaFlagsSP.TILT_RIGHT_MADS
ALL_TILT_SAFETY_FLAGS = TeslaSafetyFlagsSP.MADS_TILT_LEFT | TeslaSafetyFlagsSP.MADS_TILT_RIGHT
FUNCTIONS = (ScrollTiltFunction.OFF, ScrollTiltFunction.PERSONALITY, ScrollTiltFunction.MADS)


def _car(brand: str = "tesla", flags: int = TeslaFlagsSP.HAS_VEHICLE_BUS | TeslaFlagsSP.HAS_SWC_STATUS,
         safety_param: int = TeslaSafetyFlagsSP.HAS_VEHICLE_BUS) -> tuple[structs.CarParams, structs.CarParamsSP]:
  CP = structs.CarParams()
  CP.brand = brand
  CP_SP = structs.CarParamsSP()
  CP_SP.flags = int(flags)
  CP_SP.safetyParam = safety_param
  return CP, CP_SP


def _tilt(params: dict, **car) -> tuple[int, int]:
  """(CP_SP.flags, CP_SP.safetyParam) after the tilt init, the tilt bits only"""
  CP, CP_SP = _car(**car)
  _initialize_tesla_scroll_tilt(CP, CP_SP, params)
  return CP_SP.flags & ALL_TILT_FLAGS, CP_SP.safetyParam & ALL_TILT_SAFETY_FLAGS


def _expected(left: int, right: int) -> tuple[int, int]:
  flags = safety = 0
  for click, function in (("left", left), ("right", right)):
    flag, safety_flag = TILT_FLAGS.get((click, function), (0, 0))
    flags |= flag
    safety |= safety_flag
  return flags, safety


class TestTeslaScrollTiltInit(unittest.TestCase):
  def test_defaults(self):
    """Absent params: tilt left = personality, tilt right = MADS"""
    self.assertEqual(_expected(ScrollTiltFunction.PERSONALITY, ScrollTiltFunction.MADS), _tilt({}))
    self.assertEqual((TeslaFlagsSP.TILT_LEFT_PERSONALITY | TeslaFlagsSP.TILT_RIGHT_MADS, TeslaSafetyFlagsSP.MADS_TILT_RIGHT), _tilt({}))

  def test_every_mapping(self):
    """Each click gets exactly the flag of its function, and a MADS click also its panda bit: the panda's MADS clicks
    and openpilot's are set together here, so they can never disagree"""
    for left, right in itertools.product(FUNCTIONS, repeat=2):
      for as_str in (False, True):
        with self.subTest(left=left, right=right, as_str=as_str):
          params = {"TeslaRightScrollTiltLeft": str(left) if as_str else left, "TeslaRightScrollTiltRight": str(right) if as_str else right}
          flags, safety = _tilt(params)
          self.assertEqual(_expected(left, right), (flags, safety))
          self.assertEqual(bool(flags & TeslaFlagsSP.TILT_LEFT_MADS), bool(safety & TeslaSafetyFlagsSP.MADS_TILT_LEFT))
          self.assertEqual(bool(flags & TeslaFlagsSP.TILT_RIGHT_MADS), bool(safety & TeslaSafetyFlagsSP.MADS_TILT_RIGHT))

  def test_one_absent_param_keeps_its_default(self):
    self.assertEqual(_expected(ScrollTiltFunction.MADS, ScrollTiltFunction.MADS), _tilt({"TeslaRightScrollTiltLeft": 2}))
    self.assertEqual(_expected(ScrollTiltFunction.PERSONALITY, ScrollTiltFunction.OFF), _tilt({"TeslaRightScrollTiltRight": 0}))

  def test_out_of_range_or_unparsable_is_off(self):
    for bad in (3, 4, -1, 255, "3", "x", "", "1.5", None, b"\x00"):
      with self.subTest(bad=bad):
        self.assertEqual((0, 0), _tilt({"TeslaRightScrollTiltLeft": bad, "TeslaRightScrollTiltRight": bad}))
        self.assertEqual(_expected(ScrollTiltFunction.OFF, ScrollTiltFunction.MADS), _tilt({"TeslaRightScrollTiltLeft": bad}))

  def test_needs_the_vehicle_bus_and_the_switch_status(self):
    """The tilt is read from VCLEFT_switchStatus on the vehicle bus. A MADS-mapped tilt makes the panda RX check it, so a
    car that does not send it must get no tilt function at all, or the panda would refuse controls"""
    params = {"TeslaRightScrollTiltLeft": 2, "TeslaRightScrollTiltRight": 2}
    for flags in (0, TeslaFlagsSP.HAS_VEHICLE_BUS, TeslaFlagsSP.HAS_SWC_STATUS):
      with self.subTest(flags=flags):
        self.assertEqual((0, 0), _tilt(params, flags=flags))
    self.assertEqual((0, 0), _tilt(params, brand="toyota"))

  def test_mads_off_maps_no_click_to_mads(self):
    """With MADS off a MADS click gets no function on either side (no flag, no panda bit, so no 0x3C2 RX check for a
    button that does nothing); a personality click keeps its function. Absent, Mads is on, its default"""
    for mads in (False, 0, "0", "False", "false"):
      for left, right in itertools.product(FUNCTIONS, repeat=2):
        with self.subTest(mads=mads, left=left, right=right):
          off_if_mads = [ScrollTiltFunction.OFF if f == ScrollTiltFunction.MADS else f for f in (left, right)]
          self.assertEqual(_expected(*off_if_mads), _tilt({"TeslaRightScrollTiltLeft": left, "TeslaRightScrollTiltRight": right, "Mads": mads}))
      with self.subTest(mads=mads, params="defaults"):
        self.assertEqual(_expected(ScrollTiltFunction.PERSONALITY, ScrollTiltFunction.OFF), _tilt({"Mads": mads}))
    for mads in (True, 1, "1", "True"):
      with self.subTest(mads=mads):
        self.assertEqual(_expected(ScrollTiltFunction.MADS, ScrollTiltFunction.MADS),
                         _tilt({"TeslaRightScrollTiltLeft": 2, "TeslaRightScrollTiltRight": 2, "Mads": mads}))
    self.assertEqual(_expected(ScrollTiltFunction.PERSONALITY, ScrollTiltFunction.MADS), _tilt({}))

  def test_keeps_the_other_bits(self):
    """The tilt bits are OR-ed in: the vehicle bus and screen button bits set before stay"""
    other_flags = TeslaFlagsSP.HAS_VEHICLE_BUS | TeslaFlagsSP.HAS_SWC_STATUS | TeslaFlagsSP.MADS_SCREEN_BUTTON_5_FINGER | TeslaFlagsSP.COOP_STEERING
    other_safety = TeslaSafetyFlagsSP.HAS_VEHICLE_BUS | TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_5_FINGER
    CP, CP_SP = _car(flags=other_flags, safety_param=other_safety)
    _initialize_tesla_scroll_tilt(CP, CP_SP, {"TeslaRightScrollTiltLeft": "2", "TeslaRightScrollTiltRight": "1"})
    self.assertEqual(other_flags | TeslaFlagsSP.TILT_LEFT_MADS | TeslaFlagsSP.TILT_RIGHT_PERSONALITY, CP_SP.flags)
    self.assertEqual(other_safety | TeslaSafetyFlagsSP.MADS_TILT_LEFT, CP_SP.safetyParam)


class TestTeslaMadsScreenButtonInit(unittest.TestCase):
  SELECTIONS = {
    MadsScreenButtonType.OFF: (0, 0),
    MadsScreenButtonType.THREE_FINGER: (TeslaFlagsSP.MADS_SCREEN_BUTTON_3_FINGER, TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_3_FINGER),
    MadsScreenButtonType.FOUR_FINGER: (TeslaFlagsSP.MADS_SCREEN_BUTTON_4_FINGER, TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_4_FINGER),
    MadsScreenButtonType.FIVE_FINGER: (TeslaFlagsSP.MADS_SCREEN_BUTTON_5_FINGER, TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_5_FINGER),
  }
  SCREEN_FLAGS = TeslaFlagsSP.MADS_SCREEN_BUTTON_3_FINGER | TeslaFlagsSP.MADS_SCREEN_BUTTON_4_FINGER | TeslaFlagsSP.MADS_SCREEN_BUTTON_5_FINGER
  SCREEN_SAFETY_FLAGS = (TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_3_FINGER | TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_4_FINGER |
                         TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_5_FINGER)

  def _screen(self, params: dict, **car) -> tuple[int, int]:
    CP, CP_SP = _car(**car)
    _initialize_tesla_mads_screen_button(CP, CP_SP, params)
    return CP_SP.flags & self.SCREEN_FLAGS, CP_SP.safetyParam & self.SCREEN_SAFETY_FLAGS

  def test_every_selection(self):
    for selection, expected in self.SELECTIONS.items():
      with self.subTest(selection=selection):
        self.assertEqual(expected, self._screen({"TeslaMadsScreenButton": selection}))
    self.assertEqual((0, 0), self._screen({}))  # absent: Off
    self.assertEqual((0, 0), self._screen({"TeslaMadsScreenButton": 5}))  # a finger count is not an ordinal: Off

  def test_needs_the_vehicle_bus(self):
    self.assertEqual((0, 0), self._screen({"TeslaMadsScreenButton": MadsScreenButtonType.THREE_FINGER}, flags=0))
    self.assertEqual((0, 0), self._screen({"TeslaMadsScreenButton": MadsScreenButtonType.THREE_FINGER}, brand="toyota"))


class TestTeslaCarStartFlags(unittest.TestCase):
  """The car start end to end: the fingerprint, then the params through setup_interfaces"""

  def _car_start(self, vehicle_bus_addrs, params):
    fingerprint = gen_empty_fingerprint()
    for addr in vehicle_bus_addrs:
      fingerprint[1][addr] = 8
    CP = CarInterface.get_params(CAR.TESLA_MODEL_3, fingerprint, [], False, False, False)
    CP_SP = CarInterface.get_params_sp(CP, CAR.TESLA_MODEL_3, fingerprint, [], False, False, False)
    setup_interfaces(CarInterface, CP, CP_SP, [{k: v} for k, v in params.items()])
    return CP_SP

  def test_tilt_needs_the_switch_status_in_the_fingerprint(self):
    params = {"TeslaMadsScreenButton": MadsScreenButtonType.FIVE_FINGER, "TeslaRightScrollTiltLeft": 1, "TeslaRightScrollTiltRight": 2}
    CP_SP = self._car_start((0x3DF, 0x3C2), params)
    self.assertEqual(TeslaFlagsSP.HAS_VEHICLE_BUS | TeslaFlagsSP.HAS_SWC_STATUS | TeslaFlagsSP.MADS_SCREEN_BUTTON_5_FINGER |
                     TeslaFlagsSP.TILT_LEFT_PERSONALITY | TeslaFlagsSP.TILT_RIGHT_MADS, CP_SP.flags)
    self.assertEqual(TeslaSafetyFlagsSP.HAS_VEHICLE_BUS | TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_5_FINGER | TeslaSafetyFlagsSP.MADS_TILT_RIGHT,
                     CP_SP.safetyParam)

    CP_SP = self._car_start((0x3DF,), params)  # the vehicle bus without the switch status: no tilt at all
    self.assertEqual(TeslaFlagsSP.HAS_VEHICLE_BUS | TeslaFlagsSP.MADS_SCREEN_BUTTON_5_FINGER, CP_SP.flags)
    self.assertEqual(TeslaSafetyFlagsSP.HAS_VEHICLE_BUS | TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_5_FINGER, CP_SP.safetyParam)

    CP_SP = self._car_start((0x3C2,), params)  # the switch status alone is not the vehicle bus
    self.assertEqual(TeslaFlagsSP.HAS_SWC_STATUS, CP_SP.flags)
    self.assertEqual(0, CP_SP.safetyParam)

  def _panda_rx_check_addrs(self, CP, CP_SP) -> list[int]:
    """The RX checks the panda's Tesla mode installs from this car start, as pandad sets it up"""
    safety = libsafety_py.libsafety
    self.addCleanup(safety.init_tests)
    self.addCleanup(safety.set_current_safety_param_sp, 0)
    safety.set_current_safety_param_sp(CP_SP.safetyParam)
    self.assertEqual(0, safety.set_safety_hooks(structs.CarParams.SafetyModel.tesla, CP.safetyConfigs[0].safetyParam))
    cfg = safety.safety_a.setup.current_safety_config
    return [cfg.rx_checks[i].msg[0].addr for i in range(cfg.rx_checks_len)]

  def test_mads_off_arms_no_switch_status_check(self):
    """The default tilt right = MADS on a car with MADS off: no MADS click on either side, so the panda installs the
    plain vehicle-bus RX checks, without 0x3C2. With MADS on, the same car start checks 0x3C2"""
    fingerprint = gen_empty_fingerprint()
    fingerprint[1][0x3DF] = fingerprint[1][0x3C2] = 8
    for mads, checked in ((False, False), (True, True)):
      with self.subTest(mads=mads):
        CP = CarInterface.get_params(CAR.TESLA_MODEL_3, fingerprint, [], False, False, False)
        CP_SP = CarInterface.get_params_sp(CP, CAR.TESLA_MODEL_3, fingerprint, [], False, False, False)
        # openpilot passes the Mads param as a bool: str() of it is what _initialize_tesla_scroll_tilt reads
        setup_interfaces(CarInterface, CP, CP_SP, [{"Mads": str(mads)}, {"TeslaRightScrollTiltLeft": "1"}, {"TeslaRightScrollTiltRight": "2"}])
        self.assertEqual(checked, bool(CP_SP.flags & TeslaFlagsSP.TILT_RIGHT_MADS))
        self.assertTrue(CP_SP.flags & TeslaFlagsSP.TILT_LEFT_PERSONALITY)
        addrs = self._panda_rx_check_addrs(CP, CP_SP)
        self.assertEqual((True, checked), (0x3DF in addrs, 0x3C2 in addrs))


if __name__ == "__main__":
  unittest.main()
