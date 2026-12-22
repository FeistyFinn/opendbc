"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import itertools
import unittest
from types import SimpleNamespace

from opendbc.car import Bus, structs
from opendbc.can import CANDefine, CANPacker
from opendbc.can.parser import CANParser
from opendbc.car.tesla.values import CANBUS, CAR, DBC
from opendbc.sunnypilot.car.tesla.carstate_ext import CarStateExt
from opendbc.sunnypilot.car.tesla.values import ScrollTiltFunction, TeslaFlagsSP

ButtonType = structs.CarState.ButtonEvent.Type


def _ext(fingers: int = 5) -> CarStateExt:
  """fingers == 0 means MadsScreenButtonType.OFF: no finger flag is set at all."""
  cp_sp = structs.CarParamsSP()
  flags = TeslaFlagsSP.HAS_VEHICLE_BUS.value
  if fingers == 5:
    flags |= TeslaFlagsSP.MADS_SCREEN_BUTTON_5_FINGER.value
  elif fingers == 4:
    flags |= TeslaFlagsSP.MADS_SCREEN_BUTTON_4_FINGER.value
  elif fingers == 3:
    flags |= TeslaFlagsSP.MADS_SCREEN_BUTTON_3_FINGER.value
  cp_sp.flags = flags
  return CarStateExt(structs.CarParams(), cp_sp)


def _feed(ext: CarStateExt, counts: list[int]) -> list[tuple[bool, object]]:
  """Feed a sequence of active-touch-point counts; return the flattened (pressed, type) events."""
  out = []
  for c in counts:
    out.extend((be.pressed, be.type) for be in ext.mads_gesture_button_events(c))
  return out


def _lkas_presses(events) -> int:
  return sum(1 for pressed, t in events if pressed and t == ButtonType.lkas)


# --- scroll-wheel genericToggle (drives the full update() path) ---

def _ext_no_vehicle_bus() -> CarStateExt:
  # CarStateExt without the vehicle bus, so update() skips the infotainment N-finger path and only the
  # party-bus scroll-wheel logic runs. Inject the real party CANDefine the way the mixed CarState does.
  cp_sp = structs.CarParamsSP()
  cp_sp.flags = 0
  ext = CarStateExt(structs.CarParams(), cp_sp)
  ext.can_define = CANDefine("tesla_model3_party")
  return ext


def _parsers(scroll: int):
  # Minimal fake CAN parsers with the .vl entries update() reads (speed-limit + scroll wheel).
  return {
    Bus.party: SimpleNamespace(vl={"DI_state": {"DI_speedUnits": 0},
                                   "UI_warning": {"scrollWheelPressed": scroll}}),
    Bus.ap_party: SimpleNamespace(vl={"DAS_status": {"DAS_fusedSpeedLimit": 0}}),
  }


class TestCarStateExt(unittest.TestCase):
  def test_finger_count_from_flags(self):
    assert _ext(5).mads_screen_button_fingers == 5
    assert _ext(4).mads_screen_button_fingers == 4
    assert _ext(3).mads_screen_button_fingers == 3
    assert _ext(0).mads_screen_button_fingers == 0  # no finger bit set -> screen button OFF

  def test_off_emits_no_gesture_events(self):
    # MadsScreenButtonType.OFF sets no finger flag: the screen gesture is fully disabled, so no touch
    # count -- however high -- may emit an lkas ButtonEvent. Mirrors panda's `fingers != 0U` gate.
    assert _feed(_ext(0), [0, 3, 4, 5, 6, 5, 0, 5, 0]) == []

  def test_clean_gesture_is_one_toggle(self):
    # fingers land 0->5 then lift 5->0: exactly one lkas toggle, no unknown events
    evs = _feed(_ext(5), [0, 1, 2, 3, 4, 5, 4, 3, 2, 1, 0])
    assert _lkas_presses(evs) == 1
    assert all(t == ButtonType.lkas for _, t in evs)

  def test_jitter_while_held_does_not_retoggle(self):
    # reach 5, then the count bounces 4<->5 while the user holds 5 fingers: still ONE toggle
    evs = _feed(_ext(5), [0, 5, 4, 5, 4, 5, 4, 5, 0])
    assert _lkas_presses(evs) == 1

  def test_rearm_requires_return_to_zero(self):
    # never lifting all fingers (count stays >= 1) must not re-fire, even dipping below/above N
    evs = _feed(_ext(5), [0, 5, 6, 4, 6, 5, 1, 5])
    assert _lkas_presses(evs) == 1

  def test_two_separate_gestures_two_toggles(self):
    # gesture, full release to 0, gesture again -> two toggles
    evs = _feed(_ext(5), [0, 5, 0, 5, 0])
    assert _lkas_presses(evs) == 2

  def test_below_threshold_never_toggles(self):
    # 3-finger map zoom / 4-finger brush with N=5 must never engage
    evs = _feed(_ext(5), [0, 1, 2, 3, 2, 0, 3, 4, 3, 0])
    assert evs == []

  def test_no_unknown_events_ever(self):
    # exhaustive ramp up and down emits only lkas events (never the old spurious unknown)
    evs = _feed(_ext(5), list(range(8)) + list(range(7, -1, -1)))
    assert ButtonType.unknown not in [t for _, t in evs]

  def test_lower_threshold_still_single_toggle(self):
    # with N=4 a clean 4-finger gesture is one toggle and 3 fingers never fires
    evs = _feed(_ext(4), [0, 3, 0, 4, 5, 4, 0])
    assert _lkas_presses(evs) == 1

  # --- coop-steering FF telemetry (CarStateSP.coopSteering) ---

  def test_coop_steering_telemetry_populates_carstatesp(self):
    # carstate_ext logs the carcontroller's coop_steer internals to CarStateSP.coopSteering for
    # data-gathering; must be best-effort (never raise). Shadow-only: the FF is always computed +
    # logged while coop steering is on but never applied, so inertiaCompActive is always False and
    # shadowActive == coopActive.
    ext = _ext(5)
    ext.CP_SP.flags |= TeslaFlagsSP.COOP_STEERING.value

    # before the carcontroller stashes anything: no-op, no crash
    ret_sp = structs.CarStateSP()
    ext.update_coop_steering_sp(ret_sp)
    assert ret_sp.coopSteering.alphaFilt == 0.0

    # carcontroller stashes its coop_steer (faked)
    ext.coop_steering_debug = SimpleNamespace(alpha_filt_last=3.2, tau_inertia_last=0.25,
                                              tau_intent_last=1.75, inertia_j_used=0.08, angle_override=4.1,
                                              coop_apply_angle_sat_last=6.3)
    ret_sp = structs.CarStateSP()
    ext.update_coop_steering_sp(ret_sp)
    c = ret_sp.coopSteering
    # coop on -> FF logged in shadow; never applied live
    assert c.coopActive and c.shadowActive and not c.inertiaCompActive
    assert abs(c.alphaFilt - 3.2) < 1e-6 and abs(c.inertiaJUsed - 0.08) < 1e-6 and abs(c.angleOverride - 4.1) < 1e-6
    # delivered (post-saturation) angle -- distinct from the raw offset
    assert abs(c.blendedAngleDeg - 6.3) < 1e-6 and c.blendedAngleDeg != c.angleOverride

    # coop off -> not active, not shadow
    ext.CP_SP.flags &= ~TeslaFlagsSP.COOP_STEERING.value
    ret_sp = structs.CarStateSP()
    ext.update_coop_steering_sp(ret_sp)
    c = ret_sp.coopSteering
    assert not c.coopActive and not c.inertiaCompActive and not c.shadowActive
    assert abs(c.alphaFilt - 3.2) < 1e-6  # FF telemetry still logged regardless

    # a malformed debug object must never raise (telemetry is best-effort)
    ext.coop_steering_debug = SimpleNamespace()  # missing attrs
    ext.update_coop_steering_sp(structs.CarStateSP())

  def test_generic_toggle_tracks_scroll_wheel(self):
    ext = _ext_no_vehicle_bus()
    ret, ret_sp = structs.CarState(), structs.CarStateSP()
    ext.update_ext(ret, ret_sp, _parsers(scroll=0))
    assert not ret.genericToggle
    ext.update_ext(ret, ret_sp, _parsers(scroll=1))
    assert ret.genericToggle

  def test_gas_scroll_pulses_never_emit_gap_adjust(self):
    # scrollWheelPressed also rises on plain scroll ROLLING, so gas + cruise + scroll activity must never
    # become a gapAdjustCruise press (it stepped the driving personality by itself). genericToggle is
    # still mirrored for logging.
    ext = _ext_no_vehicle_bus()
    ret_sp = structs.CarStateSP()
    for scroll in (0, 1, 0, 1, 0, 1, 1, 0):
      ret = structs.CarState()  # each frame is a FRESH CarState; only ext state persists
      ret.gasPressed = True
      ret.cruiseState.enabled = True
      ext.update_ext(ret, ret_sp, _parsers(scroll=scroll))
      assert len(ret.buttonEvents) == 0
      assert ret.genericToggle == bool(scroll)

  def test_update_preserves_base_button_events(self):
    # ext.update_ext() runs AFTER base carstate.py has already populated ret.buttonEvents (e.g. the ACC
    # cancel emitted on DAS_accState->13). It must APPEND its own events, not replace the list,
    # or the stock cancel/disengage ButtonEvent is dropped before it reaches controls.
    ext = _ext_no_vehicle_bus()
    ret, ret_sp = structs.CarState(), structs.CarStateSP()
    ret.buttonEvents = [structs.CarState.ButtonEvent(pressed=True, type=ButtonType.cancel)]
    ret.gasPressed = True
    ret.cruiseState.enabled = True
    ext.update_ext(ret, ret_sp, _parsers(scroll=1))
    types = [be.type for be in ret.buttonEvents]
    assert ButtonType.cancel in types            # base ACC-cancel preserved (regression guard)
    assert ButtonType.gapAdjustCruise not in types  # the gas+scroll combo is gone


# --- right scroll-wheel tilt (VCLEFT_switchStatus, 0x3C2 on the vehicle bus), through the real vehicle-bus CANParser ---

SNA, OFF, ON, FAULT = 0, 1, 2, 3  # VCLEFT_swcRightTiltLeft / _swcRightTiltRight
PERSONALITY, MADS = ScrollTiltFunction.PERSONALITY, ScrollTiltFunction.MADS
VEHICLE_PACKER = CANPacker("tesla_model3_vehicle")
TILT_FLAGS = {
  ("left", PERSONALITY): TeslaFlagsSP.TILT_LEFT_PERSONALITY, ("left", MADS): TeslaFlagsSP.TILT_LEFT_MADS,
  ("right", PERSONALITY): TeslaFlagsSP.TILT_RIGHT_PERSONALITY, ("right", MADS): TeslaFlagsSP.TILT_RIGHT_MADS,
}
FINGER_FLAGS = {3: TeslaFlagsSP.MADS_SCREEN_BUTTON_3_FINGER, 4: TeslaFlagsSP.MADS_SCREEN_BUTTON_4_FINGER,
                5: TeslaFlagsSP.MADS_SCREEN_BUTTON_5_FINGER}
LKAS = [(True, ButtonType.lkas), (False, ButtonType.lkas)]
GAP = [(True, ButtonType.gapAdjustCruise), (False, ButtonType.gapAdjustCruise)]


def _switch(left=OFF, right=OFF, mux=1):
  # the packer ignores the mux: in a mux 0 frame these bits are VCLEFT_frontSeatTrackBack / _frontSeatTrackForward
  values = {"VCLEFT_switchStatusIndex": mux, "VCLEFT_swcRightTiltLeft": left, "VCLEFT_swcRightTiltRight": right}
  return VEHICLE_PACKER.make_can_msg("VCLEFT_switchStatus", 1, values)


def _touch(touch_points):
  return VEHICLE_PACKER.make_can_msg("UI_status2", 1, {"UI_activeTouchPoints": touch_points})


def _car_params_sp(left=ScrollTiltFunction.OFF, right=ScrollTiltFunction.OFF, fingers=0, vehicle_bus=True) -> structs.CarParamsSP:
  CP_SP = structs.CarParamsSP()
  flags = (TeslaFlagsSP.HAS_VEHICLE_BUS | TeslaFlagsSP.HAS_SWC_STATUS) if vehicle_bus else 0
  flags |= TILT_FLAGS.get(("left", left), 0) | TILT_FLAGS.get(("right", right), 0) | FINGER_FLAGS.get(fingers, 0)
  CP_SP.flags = int(flags)
  return CP_SP


class _TiltCar:
  """carstate_ext with the vehicle-bus parser it builds for itself (get_parser), fed one ~10 ms update at a time"""

  def __init__(self, left=ScrollTiltFunction.OFF, right=ScrollTiltFunction.OFF, fingers=0):
    CP = structs.CarParams()
    CP.carFingerprint = CAR.TESLA_MODEL_3
    CP_SP = _car_params_sp(left, right, fingers)
    self.ext = CarStateExt(CP, CP_SP)
    self.ext.can_define = CANDefine("tesla_model3_party")
    self.parsers = {**_parsers(scroll=0), **CarStateExt.get_parser(CP, CP_SP)}
    self.t = 0

  def update(self, *frames, base_events=()) -> list[tuple[bool, object]]:
    self.t += 10_000_000
    self.parsers[Bus.adas].update([(self.t, list(frames))])
    ret = structs.CarState()
    ret.buttonEvents = [structs.CarState.ButtonEvent(pressed=True, type=t) for t in base_events]
    self.ext.update_ext(ret, structs.CarStateSP(), self.parsers)
    return [(be.pressed, be.type) for be in ret.buttonEvents]

  def presses(self, updates, button_type=ButtonType.lkas) -> int:
    """Feeds each update (a tuple of frames) in order, returning the press events of button_type"""
    return sum(_presses(self.update(*frames), button_type) for frames in updates)


def _presses(events, button_type) -> int:
  return sum(1 for pressed, t in events if pressed and t == button_type)


class TestScrollTilt(unittest.TestCase):
  def test_functions_from_flags(self):
    for left, right in itertools.product((ScrollTiltFunction.OFF, PERSONALITY, MADS), repeat=2):
      with self.subTest(left=left, right=right):
        ext = CarStateExt(structs.CarParams(), _car_params_sp(left, right))
        self.assertEqual((left, right), (ext.tilt_left_function, ext.tilt_right_function))

  def test_parser_registers_switch_status_only_with_a_tilt(self):
    """UI_status2 is registered up front on every vehicle-bus car (only `vl` adds a message lazily), exactly as `vl`
    would add it (alive-checked, rate learned), so its first frames are not dropped. VCLEFT_switchStatus is registered
    only with a tilt mapped, with ignore_alive, since the panda is the liveness authority for it"""
    CP = structs.CarParams()
    CP.carFingerprint = CAR.TESLA_MODEL_3
    self.assertEqual({}, CarStateExt.get_parser(CP, _car_params_sp(MADS, MADS, vehicle_bus=False)))
    lazy = CANParser(DBC[CAR.TESLA_MODEL_3][Bus.adas], [], CANBUS.vehicle)
    lazy.vl["UI_status2"]  # what a lazy registration builds
    for fingers in (0, 5):
      with self.subTest(fingers=fingers):
        parser = CarStateExt.get_parser(CP, _car_params_sp(fingers=fingers))[Bus.adas]
        self.assertEqual({0x3DF}, parser.addresses)
        self.assertEqual(lazy.message_states[0x3DF], parser.message_states[0x3DF])
    for left, right in ((PERSONALITY, ScrollTiltFunction.OFF), (ScrollTiltFunction.OFF, MADS), (MADS, PERSONALITY)):
      with self.subTest(left=left, right=right):
        parser = CarStateExt.get_parser(CP, _car_params_sp(left, right))[Bus.adas]
        self.assertEqual({0x3C2, 0x3DF}, parser.addresses)
        self.assertTrue(parser.message_states[0x3C2].ignore_alive)
        self.assertEqual(lazy.message_states[0x3DF], parser.message_states[0x3DF])

  def test_first_update_screen_press_is_not_dropped(self):
    """A screen press in the parser's very first update is an edge the panda sees, so openpilot must raise its lkas
    event too, with or without a tilt mapped. A lazily added UI_status2 would miss that update's frames"""
    for left, right in ((ScrollTiltFunction.OFF, ScrollTiltFunction.OFF), (PERSONALITY, MADS)):
      with self.subTest(left=left, right=right):
        car = _TiltCar(left, right, fingers=5)
        self.assertEqual(LKAS, car.update(_touch(5)))

  def test_missing_switch_status_is_no_can_error(self):
    """0x3C2 never arriving raises no openpilot canError (NaN = ignore_alive), unlike a message the parser checks"""
    car = _TiltCar(right=MADS, fingers=5)
    for i in range(300):  # 3 s, UI_status2 at 2 Hz
      car.update(*([_touch(0)] if i % 50 == 0 else []))
      self.assertTrue(car.parsers[Bus.adas].can_valid)

  def test_mads_one_event_per_rising_edge(self):
    car = _TiltCar(right=MADS)
    self.assertEqual([], car.update(_switch()))
    self.assertEqual(LKAS, car.update(_switch(right=ON)))
    self.assertEqual(0, car.presses([(_switch(right=ON),)] * 20))  # held: one event
    self.assertEqual([], car.update(_switch()))
    self.assertEqual(LKAS, car.update(_switch(right=ON)))

  def test_several_frames_in_one_update(self):
    """The frames of one update are read in order, each a step of the level"""
    car = _TiltCar(right=MADS)
    self.assertEqual(LKAS * 2, car.update(_switch(right=ON), _switch(), _switch(right=ON)))
    self.assertEqual([], car.update(_switch(right=ON), _switch(right=ON)))
    self.assertEqual(LKAS, car.update(_switch(), _switch(right=ON), _switch(right=ON)))

  def test_only_mux_1_and_on(self):
    """Mux 0 holds the seat track switches on the tilt bits (mux 2 none): they never press nor release the tilt, even
    as the update's last frame (what `vl` would hold). SNA and FAULT are no press, like OFF"""
    car = _TiltCar(left=PERSONALITY, right=MADS)
    for mux in (0, 2, 3):
      with self.subTest(mux=mux):
        self.assertEqual([], car.update(_switch(), _switch(ON, ON, mux=mux)))
        self.assertEqual(LKAS + GAP, car.update(_switch(ON, ON)))
        self.assertEqual([], car.update(_switch(ON, ON), _switch(OFF, OFF, mux=mux), _switch(SNA, SNA, mux=mux)))
        self.assertEqual([], car.update(_switch(ON, ON, mux=mux), _switch(), _switch(ON, ON, mux=mux)))
    for released in (SNA, OFF, FAULT):
      with self.subTest(released=released):
        self.assertEqual([], car.update(_switch(released, released)))
        self.assertEqual(LKAS + GAP, car.update(_switch(ON, ON)))
        self.assertEqual([], car.update(_switch(released, released)))

  def test_personality_emits_gap_adjust(self):
    """A personality click is a gap adjust press and release (selfdrived steps the personality on the release), once
    per press, and never a MADS button"""
    car = _TiltCar(left=PERSONALITY)
    self.assertEqual(GAP, car.update(_switch(left=ON)))
    self.assertEqual([], car.update(_switch(left=ON)))
    self.assertEqual([], car.update(_switch(right=ON)))  # the other click is Off
    self.assertEqual(GAP, car.update(_switch(left=ON)))

  def test_personality_is_per_click(self):
    """Personality is openpilot-only, so each click has its own edge (unlike the MADS level)"""
    car = _TiltCar(left=PERSONALITY, right=PERSONALITY)
    self.assertEqual(2, car.presses([(_switch(left=ON),), (_switch(ON, ON),), (_switch(right=ON),)], ButtonType.gapAdjustCruise))
    self.assertEqual(GAP, car.update(_switch(ON, ON)))  # the left click again

  def test_both_clicks_mads_are_one_level(self):
    """Both clicks mapped to MADS make one level, the OR, as on the panda: going from one click straight to the other
    with no OFF frame between is no new edge"""
    car = _TiltCar(left=MADS, right=MADS)
    switch_left, switch_right, switch_both = _switch(left=ON), _switch(right=ON), _switch(ON, ON)
    self.assertEqual(1, car.presses([(switch_left,), (switch_right,), (switch_both,), (switch_left,), (switch_right, switch_left)]))
    self.assertEqual(1, car.presses([(_switch(),), (switch_right,)]))

  def test_off_emits_nothing(self):
    car = _TiltCar(right=MADS)  # the left click is Off
    self.assertEqual(0, car.presses([(_switch(left=ON),), (_switch(),), (_switch(left=ON),)]))
    car = _TiltCar(fingers=5)  # no click mapped: the parser does not even read 0x3C2
    self.assertEqual([], car.update(_switch(ON, ON)))
    self.assertEqual([], car.update(_switch(), _switch(ON, ON)))

  def test_mads_and_personality_together(self):
    car = _TiltCar(left=PERSONALITY, right=MADS)
    self.assertEqual(LKAS + GAP, car.update(_switch(ON, ON)))
    self.assertEqual(GAP, car.update(_switch(OFF, ON), _switch(ON, ON)))  # the MADS click stays on
    self.assertEqual(LKAS, car.update(_switch(ON, OFF), _switch(ON, ON)))  # the personality click stays on

  def test_gesture_alone_unchanged(self):
    """No tilt mapped: the N-finger gesture's lkas events are exactly the gesture's own"""
    car = _TiltCar(fingers=5)
    counts = [0, 5, 4, 5, 0, 1, 5, 6, 4, 0, 3, 0, 5]
    self.assertEqual(_lkas_presses(_feed(_ext(5), counts)), car.presses([(_touch(n),) for n in counts]))
    self.assertEqual(3, car.presses([(_touch(n),) for n in counts]))

  def test_tilt_suppressed_while_screen_held(self):
    """The panda's button is the OR of the screen's raw `>=` level and the tilt's: with N fingers on the screen, a tilt
    is no new edge, so it is no event either. Pressed again once the screen is clear, it is"""
    car = _TiltCar(right=MADS, fingers=3)
    self.assertEqual(LKAS, car.update(_touch(3)))
    self.assertEqual([], car.update(_switch(right=ON)))
    self.assertEqual([], car.update(_switch()))
    self.assertEqual([], car.update(_touch(4), _switch(right=ON)))  # the raw level, not the gesture's: still held
    self.assertEqual([], car.update(_switch()))
    self.assertEqual([], car.update(_touch(1)))  # below N, but the gesture is not re-armed: the panda's level is low
    self.assertEqual(LKAS, car.update(_switch(right=ON)))

  def test_gesture_suppressed_while_tilt_held(self):
    """A held tilt makes the N-finger gesture no new edge, and the gesture is used up: once the tilt is released, the
    fingers still on the screen keep the panda's level up, so no event then either"""
    car = _TiltCar(right=MADS, fingers=3)
    self.assertEqual([], car.update(_touch(0)))
    self.assertEqual(LKAS, car.update(_switch(right=ON)))
    self.assertEqual([], car.update(_touch(3)))
    self.assertEqual([], car.update(_switch()))
    self.assertEqual([], car.update(_touch(5)))
    self.assertEqual([], car.update(_touch(0)))
    self.assertEqual(LKAS, car.update(_touch(3)))
    # used up while suppressed, as when it fires: only all fingers lifting re-arms it
    self.assertEqual([], car.update(_touch(0)))
    self.assertEqual(LKAS, car.update(_switch(right=ON)))
    self.assertEqual([], car.update(_touch(3)))
    self.assertEqual([], car.update(_touch(1)))
    self.assertEqual([], car.update(_switch()))
    self.assertEqual([], car.update(_touch(3)))

  def test_both_sources_in_one_update(self):
    """The parser cannot order a UI_status2 frame against a VCLEFT_switchStatus frame in one update, so the panda may
    have seen them either way round. Both levels low at the start: the panda's button rose inside the update whatever
    the order, so exactly one event. A level high at the start: depending on the order it may not have, so none"""
    car = _TiltCar(right=MADS, fingers=3)
    car.update(_touch(0), _switch())
    self.assertEqual(LKAS, car.update(_touch(3), _switch(right=ON)))  # both rise
    self.assertEqual([], car.update(_touch(0), _switch()))
    self.assertEqual(LKAS, car.update(_touch(0), _switch(right=ON)))  # the screen low throughout: the tilt's edge
    self.assertEqual([], car.update(_touch(3), _switch()))  # the tilt falls, the screen rises: maybe no panda edge
    self.assertEqual([], car.update(_touch(0), _switch(right=ON)))  # the screen falls, the tilt rises: maybe no panda edge
    self.assertEqual([], car.update(_touch(0), _switch()))
    self.assertEqual(LKAS, car.update(_touch(3), _touch(0), _switch(right=ON)))  # a screen press inside: both low at the start
    self.assertEqual([], car.update(_switch()))
    self.assertEqual(LKAS * 2, car.update(_switch(right=ON), _switch(), _switch(right=ON)))  # screen low throughout

  def test_appends_to_base_events(self):
    car = _TiltCar(left=PERSONALITY, right=MADS)
    self.assertEqual([(True, ButtonType.cancel)] + LKAS + GAP, car.update(_switch(ON, ON), base_events=(ButtonType.cancel,)))
