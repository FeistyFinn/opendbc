"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

VTB: the MADS button on both sides of the cross-layer lockstep, fed the SAME frames. openpilot (carstate_ext) toggles
MADS on each lkas event it raises, while the panda (opendbc/safety/modes/tesla.h, here through libsafety) grants lateral
only on a rising edge of its own MADS button. An lkas event in an update in which the panda's button did not rise leaves
openpilot MADS-active with the panda refusing: the controlsMismatchLateral storm. Extra panda-only edges are harmless
(the panda exits on the heartbeat). So in every update: openpilot's lkas presses <= the panda's rising edges.

Both sides are set up from one car start (fingerprint, then the params through setup_interfaces), as pandad and card
do. openpilot reads an update's frames as one batch, keeping the order within a message but not across two, so the panda
is also fed every update in other orders across messages: the invariant must hold whichever order the frames really had.
"""
import functools
import itertools
import random
import unittest

from opendbc.can import CANDefine, CANPacker
from opendbc.car import Bus, gen_empty_fingerprint, structs
from opendbc.car.structs import CarParams
from opendbc.car.tesla.carstate import CarState
from opendbc.car.tesla.interface import CarInterface
from opendbc.car.tesla.values import CAR, DBC
from opendbc.safety.tests.common import state_buffer
from opendbc.safety.tests.libsafety import libsafety_py
from opendbc.sunnypilot.car.interfaces import setup_interfaces
from opendbc.sunnypilot.car.tesla.carstate_ext import CarStateExt
from opendbc.sunnypilot.car.tesla.tests import scroll_tilt_frames as recorded
from opendbc.sunnypilot.car.tesla.values import MadsScreenButtonType, ScrollTiltFunction

ButtonType = structs.CarState.ButtonEvent.Type
Frame = recorded.Frame

OFF, PERSONALITY, MADS = ScrollTiltFunction.OFF, ScrollTiltFunction.PERSONALITY, ScrollTiltFunction.MADS
FUNCTIONS = (OFF, PERSONALITY, MADS)
SCREEN_BUTTON = {0: MadsScreenButtonType.OFF, 3: MadsScreenButtonType.THREE_FINGER, 4: MadsScreenButtonType.FOUR_FINGER,
                 5: MadsScreenButtonType.FIVE_FINGER}
SW_SNA, SW_OFF, SW_ON, SW_FAULT = 0, 1, 2, 3  # VCLEFT_swcRightTiltLeft / _swcRightTiltRight
MADS_EDGE_RISING = 1

VEHICLE_PACKER = CANPacker("tesla_model3_vehicle")
PARTY_DEFINE = CANDefine(DBC[CAR.TESLA_MODEL_3][Bus.party])


def switch(left=SW_OFF, right=SW_OFF, mux=1) -> Frame:
  values = {"VCLEFT_switchStatusIndex": mux, "VCLEFT_swcRightTiltLeft": left, "VCLEFT_swcRightTiltRight": right}
  addr, dat, bus = VEHICLE_PACKER.make_can_msg("VCLEFT_switchStatus", 1, values)
  return bus, addr, dat


def touch(touch_points: int) -> Frame:
  addr, dat, bus = VEHICLE_PACKER.make_can_msg("UI_status2", 1, {"UI_activeTouchPoints": touch_points})
  return bus, addr, dat


@functools.cache
def car_start(left: int, right: int, fingers: int) -> tuple[structs.CarParams, structs.CarParamsSP]:
  """The car start's params, built once per config: read-only below"""
  fingerprint = gen_empty_fingerprint()
  fingerprint[1][0x3DF] = fingerprint[1][0x3C2] = 8  # the vehicle bus, with the steering wheel switches
  CP = CarInterface.get_params(CAR.TESLA_MODEL_3, fingerprint, [], False, False, False)
  CP_SP = CarInterface.get_params_sp(CP, CAR.TESLA_MODEL_3, fingerprint, [], False, False, False)
  params = {"TeslaMadsScreenButton": SCREEN_BUTTON[fingers], "TeslaRightScrollTiltLeft": left, "TeslaRightScrollTiltRight": right}
  setup_interfaces(CarInterface, CP, CP_SP, [{k: str(v)} for k, v in params.items()])
  return CP, CP_SP


def interleaved(frames: list[Frame], rng: random.Random) -> list[Frame]:
  """frames in a random order across messages, each message's own frames still in order"""
  by_message: dict[tuple[int, int], list[Frame]] = {}
  for frame in frames:
    by_message.setdefault(frame[:2], []).append(frame)
  order = [message for message, message_frames in by_message.items() for _ in message_frames]
  rng.shuffle(order)
  queues = {message: iter(message_frames) for message, message_frames in by_message.items()}
  return [next(queues[message]) for message in order]


def orders(frames: list[Frame]) -> list[list[Frame]]:
  """every order of frames across messages (each message's own frames in order)"""
  out = []
  for permutation in set(itertools.permutations(range(len(frames)))):
    ordered = [frames[i] for i in permutation]
    if all([f for f in ordered if f[:2] == m] == [f for f in frames if f[:2] == m] for m in {f[:2] for f in frames}):
      out.append(ordered)
  return sorted(out)


def rebatch(batches: list[tuple[int, list[Frame]]], batch_us: int | None) -> list[list[Frame]]:
  """The recorded batches as openpilot's updates, or merged into updates of batch_us"""
  if batch_us is None:
    return [frames for _, frames in batches]
  updates: dict[int, list[Frame]] = {}
  for t, frames in batches:
    updates.setdefault(t // batch_us, []).extend(frames)
  return [updates[k] for k in sorted(updates)]


class Lockstep:
  """One car start, both sides: the panda set up with its safety params, MADS on, as pandad does, and openpilot reading
  the car start's CANParsers through the whole Tesla CarState, or through carstate_ext alone (the same button events,
  and much faster to set up). Each update's frames go to the panda one by one, then to openpilot's parsers as one batch"""

  def __init__(self, left: int, right: int, fingers: int, full_carstate: bool = False):
    CP, CP_SP = car_start(left, right, fingers)
    self.safety = libsafety_py.libsafety
    self.safety.set_current_safety_param_sp(CP_SP.safetyParam)
    assert self.safety.set_safety_hooks(CarParams.SafetyModel.tesla, CP.safetyConfigs[0].safetyParam) == 0
    self.safety.init_tests()  # zeroes current_safety_param_sp, as in every safety test: tesla_init has read it already
    self.safety.set_mads_params(True, False, False)
    self.parsers = CarState.get_can_parsers(CP, CP_SP)
    self.CS: CarState | None = CarState(CP, CP_SP) if full_carstate else None
    self.ext = CarStateExt(CP, CP_SP)
    self.ext.can_define = PARTY_DEFINE
    self.t = 0
    self.edges = self.lkas = self.gap = 0
    self.last: structs.CarState | None = None
    # card's parsers run before pandad sets the panda's Tesla mode, which waits for the car start's CarParams: the first
    # update has no frame the panda saw
    self.update([])

  def update(self, frames: list[Frame], panda_order: list[Frame] | None = None) -> tuple[int, int]:
    """-> (the panda's MADS button rising edges, openpilot's lkas presses) in this update"""
    edges = 0
    for bus, addr, dat in frames if panda_order is None else panda_order:
      self.safety.safety_rx_hook(libsafety_py.make_CANPacket(addr, bus, dat))
      edges += self.safety.safety_a.state.m_mads_state.mads_button.transition == MADS_EDGE_RISING

    self.t += 10_000_000
    for parser in self.parsers.values():
      parser.update([(self.t, [(addr, dat, bus) for bus, addr, dat in frames])])
    if self.CS is not None:
      ret, _ = self.CS.update(self.parsers)
    else:
      ret = structs.CarState()
      self.ext.update_ext(ret, structs.CarStateSP(), self.parsers)
    lkas = sum(1 for be in ret.buttonEvents if be.pressed and be.type == ButtonType.lkas)
    self.gap += sum(1 for be in ret.buttonEvents if be.pressed and be.type == ButtonType.gapAdjustCruise)
    self.edges += edges
    self.lkas += lkas
    self.last = ret
    return edges, lkas


class TestScrollTiltLockstep(unittest.TestCase):
  def setUp(self):
    # libsafety is one process-global panda, reused by the next test in this worker: init_tests turns its MADS system
    # back off (set_safety_hooks carries it over, and Lockstep turns it on) and resets the MADS button state
    self.addCleanup(libsafety_py.libsafety.init_tests)
    self.addCleanup(libsafety_py.libsafety.set_current_safety_param_sp, 0)

  def tearDown(self):
    # as common.SafetyTestBase: no redundancy fault, and the two copies of the safety state still agree byte for byte
    self.assertFalse(libsafety_py.libsafety.safety_redundancy_fault)
    self.assertEqual(state_buffer("safety_a")[:], state_buffer("safety_b")[:])

  def assert_lockstep(self, car: Lockstep, updates: list[list[Frame]], rng: random.Random | None = None, msg=""):
    for k, frames in enumerate(updates):
      edges, lkas = car.update(frames, None if rng is None else interleaved(frames, rng))
      self.assertLessEqual(lkas, edges, f"{msg} update {k}: openpilot raised {lkas} MADS button events, the panda saw {edges} rising edges")

  # the screen at N = 3 from each start: low and armed, held (the gesture used up), low but not re-armed (1 finger left)
  SCREEN_STARTS = ([touch(0)], [touch(3)], [touch(3), touch(1)])
  TILT_STARTS = ([switch()], [switch(SW_ON, SW_ON)])
  MAPPINGS = ((OFF, MADS), (MADS, MADS), (PERSONALITY, MADS), (MADS, OFF))

  def assert_from_every_start(self, sequences: list[list[list[Frame]]]):
    """Each sequence of updates from each start, the panda fed each update in every order across messages"""
    for (left, right), screen, tilt in itertools.product(self.MAPPINGS, self.SCREEN_STARTS, self.TILT_STARTS):
      for updates in sequences:
        for panda_orders in itertools.product(*map(orders, updates)):
          with self.subTest(left=left, right=right, screen=screen, tilt=tilt, updates=panda_orders):
            car = Lockstep(left, right, 3)
            self.assert_lockstep(car, [[touch(0), switch()], *([frame] for frame in screen + tilt)])
            for frames, panda_order in zip(updates, panda_orders, strict=True):
              edges, lkas = car.update(frames, panda_order)
              self.assertLessEqual(lkas, edges)

  def test_two_sources_every_short_sequence(self):
    """Exhaustive: every two updates of at most one screen frame and one tilt frame"""
    choices = [[*t, *s] for t, s in itertools.product(([], [touch(0)], [touch(3)]), ([], [switch()], [switch(SW_ON, SW_ON)]))]
    self.assert_from_every_start([[first, second] for first, second in itertools.product(choices, repeat=2)])

  def test_two_sources_backlog_update(self):
    """Exhaustive: one update holding up to two screen frames and two tilt frames, as after a backlog (a screen press
    or release inside the update that the last frame no longer shows)"""
    screens = ([], [touch(0)], [touch(3)], [touch(3), touch(0)], [touch(0), touch(3)])
    tilts = ([], [switch()], [switch(SW_ON, SW_ON)], [switch(), switch(SW_ON, SW_ON)], [switch(SW_ON, SW_ON), switch()])
    self.assert_from_every_start([[[*t, *s]] for t, s in itertools.product(screens, tilts)])

  def test_random_streams_every_config(self):
    """Long random streams for every mapping and screen button: screen touches around N, mux 1 frames with every
    switch value, mux 0 and 2 frames with random bits, several frames per update, the panda fed each update in a random
    order across messages. Also counts the events, so a broken setup cannot pass by raising none"""
    rng = random.Random(1)
    lkas = gap = 0
    for left, right, fingers in itertools.product(FUNCTIONS, FUNCTIONS, (0, 3, 5)):
      for stream in range(3):
        car = Lockstep(left, right, fingers)
        updates = []
        for _ in range(120):
          frames = []
          for _ in range(rng.choice((0, 0, 0, 1, 1, 2))):
            frames.append(touch(rng.choice((0, 0, 1, 3, 4, 5, 6))))
          for _ in range(rng.choice((0, 1, 1, 1, 2, 3))):
            if rng.random() < 0.7:
              values = (SW_OFF, SW_OFF, SW_ON, SW_ON, SW_SNA, SW_FAULT)
              frames.append(switch(rng.choice(values), rng.choice(values)))
            else:
              dat = bytearray(rng.randbytes(8))
              dat[0] = (dat[0] & 0xFC) | rng.choice((0, 2))
              frames.append((1, 0x3C2, bytes(dat)))
          updates.append(frames)
        self.assert_lockstep(car, updates, rng, msg=f"{left=} {right=} {fingers=} {stream=}")
        lkas += car.lkas
        gap += car.gap
    self.assertGreater(lkas, 500)
    self.assertGreater(gap, 500)

  def test_recorded_tilts(self):
    """Recorded right scroll-wheel tilts, read by the whole Tesla CarState, for every mapping: each MADS press is one
    lkas event with its panda edge (and the panda grants lateral), each personality press one gap adjust, in the
    recorded batches and in coarser ones (several frames of a message per update), the panda in random orders"""
    presses = {  # window: (left tilt presses, right tilt presses), see scroll_tilt_frames.py
      "TILTS_1": (2, 0), "TILTS_2": (1, 2), "TILTS_3": (1, 1),
    }
    rng = random.Random(2)
    for name, (left_presses, right_presses) in presses.items():
      batches = getattr(recorded, name)
      for left, right, batch_us in itertools.product(FUNCTIONS, FUNCTIONS, (None, 50_000, 200_000)):
        with self.subTest(window=name, left=left, right=right, batch_us=batch_us):
          car = Lockstep(left, right, 5, full_carstate=True)
          self.assert_lockstep(car, rebatch(batches, batch_us), None if batch_us is None else rng)
          mads = (left_presses if left == MADS else 0) + (right_presses if right == MADS else 0)
          personality = (left_presses if left == PERSONALITY else 0) + (right_presses if right == PERSONALITY else 0)
          self.assertEqual((mads, mads, personality), (car.edges, car.lkas, car.gap))
          self.assertEqual(mads > 0, car.safety.get_controls_allowed_lateral())

  def test_recorded_seat_switch_is_no_tilt(self):
    """Recorded mux 0 frames whose seat track bits sit where a mux 1 frame holds the tilt left, ON: no event, and no
    panda edge, on either side, with the tilt left mapped either way"""
    for name in ("SEAT_SWITCH_1", "SEAT_SWITCH_2", "SEAT_SWITCH_3"):
      batches = getattr(recorded, name)
      self.assertTrue(any(addr == 0x3C2 and dat[0] & 3 == 0 and dat[1] & 3 == SW_ON for _, frames in batches for _, addr, dat in frames))
      for left, right in ((MADS, MADS), (PERSONALITY, MADS), (MADS, PERSONALITY)):
        with self.subTest(window=name, left=left, right=right):
          car = Lockstep(left, right, 5, full_carstate=True)
          self.assert_lockstep(car, rebatch(batches, None))
          self.assertEqual((0, 0, 0), (car.edges, car.lkas, car.gap))

  def test_recorded_wheel_roll_with_gas(self):
    """Recorded right wheel rolls with the gas pressed and cruise on (UI_warning.scrollWheelPressed pulses, no tilt):
    no gap adjust (the removed gas + scroll combo stepped the personality here) and no MADS event, on either side"""
    for left, right in ((PERSONALITY, MADS), (PERSONALITY, PERSONALITY), (MADS, MADS)):
      with self.subTest(left=left, right=right):
        car = Lockstep(left, right, 5, full_carstate=True)
        gas_cruise_scroll = 0
        for frames in rebatch(recorded.WHEEL_ROLL_WITH_GAS, None):
          edges, lkas = car.update(frames)
          self.assertLessEqual(lkas, edges)
          assert car.last is not None
          gas_cruise_scroll += car.last.gasPressed and car.last.cruiseState.enabled and car.last.genericToggle
        self.assertGreater(gas_cruise_scroll, 0)  # the window does hold what the combo fired on
        self.assertEqual((0, 0, 0), (car.edges, car.lkas, car.gap))


if __name__ == "__main__":
  unittest.main()
