"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from enum import StrEnum

from opendbc.car import Bus, structs
from opendbc.can import CANDefine
from opendbc.can.parser import CANParser
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.tesla.values import DBC, CANBUS
from opendbc.sunnypilot.car.tesla.values import ScrollTiltFunction, TeslaFlagsSP

ButtonType = structs.CarState.ButtonEvent.Type

TILT_FLAGS = (TeslaFlagsSP.TILT_LEFT_PERSONALITY | TeslaFlagsSP.TILT_LEFT_MADS |
              TeslaFlagsSP.TILT_RIGHT_PERSONALITY | TeslaFlagsSP.TILT_RIGHT_MADS)
SWITCH_ON = 2  # VCLEFT_swcRightTiltLeft / _swcRightTiltRight: 0 SNA, 1 OFF, 2 ON, 3 FAULT


def tilt_function(flags: int, personality_flag: TeslaFlagsSP, mads_flag: TeslaFlagsSP) -> int:
  if flags & mads_flag:
    return ScrollTiltFunction.MADS
  if flags & personality_flag:
    return ScrollTiltFunction.PERSONALITY
  return ScrollTiltFunction.OFF


def button_press(button_type) -> list[structs.CarState.ButtonEvent]:
  return [structs.CarState.ButtonEvent(pressed=True, type=button_type),
          structs.CarState.ButtonEvent(pressed=False, type=button_type)]


class CarStateExt:
  can_define: CANDefine

  def __init__(self, CP: structs.CarParams, CP_SP: structs.CarParamsSP):
    self.CP = CP
    self.CP_SP = CP_SP

    self.mads_gesture_armed = True
    self.coop_steering_debug = None  # carcontroller stashes its coop_steer here each frame for telemetry

    # Configured MADS screen-button finger count; 0 == MadsScreenButtonType.OFF (no screen gesture at
    # all). Mirrors panda's tesla_mads_screen_button_fingers, and like it is matched against the noisy
    # touch count with `>=` rather than upstream's `==` -- the two MUST stay in lockstep (see below).
    self.mads_screen_button_fingers = 0
    if CP_SP.flags & TeslaFlagsSP.MADS_SCREEN_BUTTON_3_FINGER:
      self.mads_screen_button_fingers = 3
    elif CP_SP.flags & TeslaFlagsSP.MADS_SCREEN_BUTTON_4_FINGER:
      self.mads_screen_button_fingers = 4
    elif CP_SP.flags & TeslaFlagsSP.MADS_SCREEN_BUTTON_5_FINGER:
      self.mads_screen_button_fingers = 5

    # VTB: the right scroll-wheel tilt function per click, from the car start's flags, never from params: the panda's
    # MADS bits were set from the same car start (opendbc/sunnypilot/car/interfaces.py _initialize_tesla_scroll_tilt)
    self.tilt_left_function = tilt_function(CP_SP.flags, TeslaFlagsSP.TILT_LEFT_PERSONALITY, TeslaFlagsSP.TILT_LEFT_MADS)
    self.tilt_right_function = tilt_function(CP_SP.flags, TeslaFlagsSP.TILT_RIGHT_PERSONALITY, TeslaFlagsSP.TILT_RIGHT_MADS)
    self.tilt_left_pressed = False
    self.tilt_right_pressed = False
    # the panda's two MADS button levels as of the last update: tesla_mads_screen_pressed and tesla_mads_tilt_pressed
    self.mads_screen_level = False
    self.mads_tilt_level = False

  def mads_gesture_button_events(self, touch_points: int) -> list[structs.CarState.ButtonEvent]:
    """One lkas toggle per deliberate N-finger screen gesture, with hysteresis to reject touch-count
    jitter. Fires a single lkas press(+release) when the active touch-point count first reaches >= N
    (while armed), then disarms until all fingers lift (count returns to 0). N == 0 is OFF: no events.

    Upstream's create_button_events(raw_count, {N: lkas}) only matched the count == N exactly and
    emitted a spurious unknown ButtonEvent for every other count, so a real N-finger tap (whose count
    bounces e.g. 4<->5 while held) re-fired lkas on every bounce -> rapid MADS toggle -> the MADS/panda
    state diverged and controlsMismatchLateral fired (TAKE CONTROL + siren)."""
    if self.mads_screen_button_fingers == 0:
      return []
    if touch_points == 0:
      self.mads_gesture_armed = True
    # VTB DIVERGENCE from upstream: `>=`, not `==`. Must stay in lockstep with the panda-side match in
    # opendbc/safety/modes/tesla.h, or openpilot and panda desync -> controlsMismatchLateral storm.
    elif touch_points >= self.mads_screen_button_fingers and self.mads_gesture_armed:
      self.mads_gesture_armed = False
      return [structs.CarState.ButtonEvent(pressed=True, type=ButtonType.lkas),
              structs.CarState.ButtonEvent(pressed=False, type=ButtonType.lkas)]
    return []

  def mads_screen_pressed(self, touch_points: int) -> bool:
    """The panda's tesla_mads_screen_pressed: the raw `>=` level of every UI_status2 frame, not the gesture's hysteresis"""
    return self.mads_screen_button_fingers != 0 and touch_points >= self.mads_screen_button_fingers

  def vehicle_bus_button_events(self, cp_adas: CANParser) -> list[structs.CarState.ButtonEvent]:
    """The MADS button (the N-finger screen gesture and the right scroll-wheel tilts mapped to MADS) and the tilts mapped
    to the driving personality, for one update.

    VTB: the lkas events must stay in lockstep with the panda's MADS button in opendbc/safety/modes/tesla.h: openpilot
    toggles MADS on each one, and the panda grants lateral only on a rising edge of its own button, so an lkas event the
    panda saw no edge for leaves openpilot MADS-active with the panda refusing -> controlsMismatchLateral storm. Extra
    panda-only edges are harmless (the panda exits on the heartbeat). Both sides therefore read the tilt the same way:
    (1) mux 1 frames only, since mux 0 reuses these bits for the seat track switches, (2) a click is pressed only when ON
    (2), never SNA/OFF/FAULT, (3) the tilt level is the OR of the clicks mapped to MADS, so going from one click straight
    to the other is no new edge, (4) the panda's button is the OR of that tilt level and the screen's raw `>=` level, so
    one source's press is no edge while the other source is held.

    One residual is closed here rather than mirrored: the parser keeps frame order within a message but not across two,
    so a UI_status2 (0x3DF) and a VCLEFT_switchStatus (0x3C2) frame inside one ~10 ms update may reach the panda in
    either order. While the screen level stays low for the whole update, the panda's button is the tilt level, whose
    frames are in order: one event per rising edge. Otherwise at most one event, and only when both levels were low when
    the update started: then the panda's button rose inside the update, in any order.

    What remains, each an lkas event the panda may have had no edge for:
    - a frame the panda saw and openpilot never received (a USB overflow drops frames on openpilot's side only).
    - a 0x3C2 frame that is not 8 bytes: the panda's RX check matches the length and drops it, the CANParser does not.
      The car start maps no tilt unless the fingerprint saw an 8-byte 0x3C2 (HAS_SWC_STATUS), so this needs a car whose
      0x3C2 changes length mid-drive: never seen (the DBC length is 8, and so is every recorded frame).
    - a press in the startup window: selfdrived's MADS acts on lkas as soon as selfdrived is initialized, which is before
      card writes ControlsReady, and pandad sets the panda's Tesla mode (which starts the button at UNAVAILABLE) on its
      next 10 Hz pass after that, so a press whose every ON frame falls in those ~10-120 ms toggles openpilot's MADS
      only. selfdrived also ignores a safety model mismatch for its first 10 s, so nothing refuses that entry. MADS then
      goes active with the panda refusing lateral (controlsMismatchLateral after 200 frames; the panda still blocks
      every steering command). A press still held when the Tesla mode starts is caught: PRESSED against UNAVAILABLE is
      a rising edge. Not specific to the tilt (the screen gesture and other brands' MADS buttons share it), but the
      default tilt right = MADS makes it reachable without opting in."""
    touch_points = int(cp_adas.vl["UI_status2"]["UI_activeTouchPoints"])
    gesture_events = self.mads_gesture_button_events(touch_points)  # keeps the gesture's arming even when suppressed

    screen_start, tilt_start = self.mads_screen_level, self.mads_tilt_level
    # every touch count of this update: the panda sees each UI_status2 frame, `vl` holds the last one
    screen_high = screen_start or any(self.mads_screen_pressed(int(n)) for n in cp_adas.vl_all["UI_status2"]["UI_activeTouchPoints"])
    self.mads_screen_level = self.mads_screen_pressed(touch_points)

    tilt_mads_presses = 0
    personality_events = []
    if self.tilt_left_function != ScrollTiltFunction.OFF or self.tilt_right_function != ScrollTiltFunction.OFF:
      # every frame of this update in order (`vl` would hold the last frame of any mux; the parser ignores the mux)
      switch_status = cp_adas.vl_all["VCLEFT_switchStatus"]
      for index, left, right in zip(switch_status["VCLEFT_switchStatusIndex"], switch_status["VCLEFT_swcRightTiltLeft"],
                                    switch_status["VCLEFT_swcRightTiltRight"], strict=True):
        if int(index) != 1:  # VCLEFT_switchStatusIndex: mux 0 holds the seat switches on these bits
          continue
        left_pressed, right_pressed = int(left) == SWITCH_ON, int(right) == SWITCH_ON
        for function, pressed, was_pressed in ((self.tilt_left_function, left_pressed, self.tilt_left_pressed),
                                               (self.tilt_right_function, right_pressed, self.tilt_right_pressed)):
          if function == ScrollTiltFunction.PERSONALITY and pressed and not was_pressed:
            personality_events += button_press(ButtonType.gapAdjustCruise)  # selfdrived steps the personality on release
        self.tilt_left_pressed, self.tilt_right_pressed = left_pressed, right_pressed

        tilt_level = ((self.tilt_left_function == ScrollTiltFunction.MADS and left_pressed) or
                      (self.tilt_right_function == ScrollTiltFunction.MADS and right_pressed))
        if tilt_level and not self.mads_tilt_level:
          tilt_mads_presses += 1
        self.mads_tilt_level = tilt_level

    if not screen_high:
      mads_presses = tilt_mads_presses  # the panda's button is the tilt level, frame by frame
    elif not (screen_start or tilt_start) and (gesture_events or tilt_mads_presses):
      mads_presses = 1  # the panda's button was low at the start, and a press began: it rose inside this update
    else:
      mads_presses = 0  # no press began, or a level was already high, so the panda's button may not have risen
    return [be for _ in range(mads_presses) for be in button_press(ButtonType.lkas)] + personality_events

  def update_ext(self, ret: structs.CarState, ret_sp: structs.CarStateSP, can_parsers: dict[StrEnum, CANParser]) -> None:
    button_events = []
    if self.CP_SP.flags & TeslaFlagsSP.HAS_VEHICLE_BUS:
      button_events += self.vehicle_bus_button_events(can_parsers[Bus.adas])

    cp_party = can_parsers[Bus.party]

    cp_ap_party = can_parsers[Bus.ap_party]

    speed_units = self.can_define.dv["DI_state"]["DI_speedUnits"].get(int(cp_party.vl["DI_state"]["DI_speedUnits"]), None)
    speed_limit = cp_ap_party.vl["DAS_status"]["DAS_fusedSpeedLimit"]
    if self.can_define.dv["DAS_status"]["DAS_fusedSpeedLimit"].get(int(speed_limit), None) in ["NONE", "UNKNOWN_SNA"]:
      ret_sp.speedLimit = 0
    else:
      if speed_units == "KPH":
        ret_sp.speedLimit = speed_limit * CV.KPH_TO_MS
      elif speed_units == "MPH":
        ret_sp.speedLimit = speed_limit * CV.MPH_TO_MS

    ret.genericToggle = cp_party.vl["UI_warning"]["scrollWheelPressed"] != 0

    # APPEND to the base carstate's events (it already set ret.buttonEvents, e.g. the ACC cancel on
    # DAS_accState->13, before calling us) -- never clobber, or the stock cancel/disengage path is lost.
    # Materialize the base events first: they are readers into ret's own capnp storage, which the
    # reassignment below reallocates (leaving stale readers -> garbage) if we don't copy them out.
    base_events = [structs.CarState.ButtonEvent(pressed=be.pressed, type=be.type) for be in ret.buttonEvents]
    ret.buttonEvents = base_events + button_events

  def update_coop_steering_sp(self, ret_sp: structs.CarStateSP) -> None:
    """Log the cooperative-steering inertia-FF internals to CarStateSP for telemetry. The FF is
    shadow-only: always computed + logged while coop steering is active, never applied to steering.
    inertiaCompActive is therefore always False; shadowActive == coopActive. (Both fields are kept
    for log-schema stability; the live-apply path was removed pending a workable J.) Sourced from the
    carcontroller's coop_steer instance, which stashes itself on this CarState each frame (1-frame
    lag). Defensive: telemetry must never break carstate."""
    coop_steer = self.coop_steering_debug
    if coop_steer is None:
      return
    try:
      sp = ret_sp.coopSteering
      coop_active = bool(self.CP_SP.flags & TeslaFlagsSP.COOP_STEERING)
      sp.coopActive = coop_active
      sp.inertiaCompActive = False        # shadow-only: FF is never applied live
      sp.shadowActive = coop_active       # FF computed + logged whenever coop steering is on
      sp.alphaFilt = float(coop_steer.alpha_filt_last)
      sp.tauInertia = float(coop_steer.tau_inertia_last)
      sp.tauIntent = float(coop_steer.tau_intent_last)
      sp.inertiaJUsed = float(coop_steer.inertia_j_used)
      sp.angleOverride = float(coop_steer.angle_override)
      sp.blendedAngleDeg = float(coop_steer.coop_apply_angle_sat_last)  # delivered angle (post-saturation)
    except Exception:  # telemetry must never break carstate
      pass

  @staticmethod
  def get_parser(CP: structs.CarParams, CP_SP: structs.CarParamsSP) -> dict[StrEnum, CANParser]:
    messages = {}

    if CP_SP.flags & TeslaFlagsSP.HAS_VEHICLE_BUS:
      # VTB: read through `vl_all`, so registered up front (only `vl` adds a message lazily, and a lazily added one misses
      # the frames of the update that adds it: a screen press there would be an edge the panda saw and openpilot did
      # not). UI_status2 at 0 Hz is what a lazily added message gets: its rate is learned and it stays alive-checked
      vehicle_messages: list[tuple[str, float]] = [("UI_status2", 0)]
      if CP_SP.flags & TILT_FLAGS:
        # VCLEFT_switchStatus at NaN = ignore_alive: a missing 0x3C2 raises no openpilot canError, since the panda, which
        # RX checks it while a tilt is mapped to MADS, is the liveness authority
        vehicle_messages.append(("VCLEFT_switchStatus", float('nan')))
      messages[Bus.adas] = CANParser(DBC[CP.carFingerprint][Bus.adas], vehicle_messages, CANBUS.vehicle)

    return messages
