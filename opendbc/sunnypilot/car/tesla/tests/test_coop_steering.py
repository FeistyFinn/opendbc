"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import unittest
from types import SimpleNamespace

from opendbc.car import structs
from opendbc.car.vehicle_model import VehicleModel
from opendbc.car.tesla.carcontroller import get_safety_CP
from opendbc.sunnypilot.car.tesla.values import TeslaFlagsSP
from opendbc.sunnypilot.car.tesla.coop_steering import (
  CoopSteeringCarController,
  CoopSteeringCarControllerParams,
  apply_bounds,
  apply_deadzone,
  get_steer_from_lat_accel,
  get_override_torque_to_angle,
  DT_LAT_CTRL,
  STEER_INERTIA_J,
  STEER_INERTIA_J_MAX,
  STEER_INERTIA_TORQUE_LIMIT,
  STEER_OVERRIDE_MIN_TORQUE,
  STEER_OVERRIDE_TORQUE_RANGE,
  STEER_OVERRIDE_MAX_LAT_ACCEL,
  STEER_OVERRIDE_TARGET_ANGLE_MAX,
  STEER_OVERRIDE_DELTA_GAIN_LIMIT,
  STEER_RESUME_RATE_LIMIT_RAMP_RATE,
)

# Tesla uses the Model Y vehicle model for lateral limiting (matches safety)
VM = VehicleModel(get_safety_CP())
STEER_ANGLE_MAX = CoopSteeringCarControllerParams.ANGLE_LIMITS.STEER_ANGLE_MAX


def _cs(steering_torque=0.0, v_ego=5.0, steering_angle=0.0, steering_rate_deg=0.0):
  out = structs.CarState()
  out.vEgo = v_ego
  out.vEgoRaw = v_ego
  out.steeringAngleDeg = steering_angle
  out.steeringTorque = steering_torque
  out.steeringRateDeg = steering_rate_deg
  return SimpleNamespace(out=out)


def _cp_sp(coop=True, inertia_j=0.0):
  # The inertia FF is shadow-only: it is always computed + logged while coop steering is active but
  # never applied to steering (the live-apply toggle was removed). inertia_j scales the logged FF.
  cp_sp = structs.CarParamsSP()
  flags = 0
  if coop:
    flags |= TeslaFlagsSP.COOP_STEERING.value
  cp_sp.flags = flags
  cp_sp.teslaCoopSteeringInertiaJ = inertia_j  # 0.0 -> module default
  return cp_sp


def _settle(controller, cp_sp, cs, apply_angle=0.0, frames=100):
  out = None
  for _ in range(frames):
    out = controller.update(apply_angle, True, cp_sp, cs, VM)
  return out


def _approx(actual, expected, rel=1e-6, abs_tol=1e-12):
  # the tolerance of pytest's approx: relative to the expected value or absolute, whichever is larger
  return abs(actual - expected) <= max(rel * abs(expected), abs_tol)


# ============================================================================
# Baseline-algorithm coverage (rate-gain collapse, high-speed, offset envelope, moving planner, transitions).
# ============================================================================


def _run_moving_planner(cp_sp, torque, v_ego, planner_step, frames):
  """Step apply_angle by planner_step each frame (a moving planner), lat_active True."""
  c = CoopSteeringCarController()
  a = 0.0
  for _ in range(frames):
    a += planner_step
    c.update(a, True, cp_sp, _cs(steering_torque=torque, v_ego=v_ego), VM)
  return c


class TestCoopSteering(unittest.TestCase):
  # --- pure helpers ---

  def test_apply_bounds(self):
    assert apply_bounds(10.0, 5.0) == 5.0
    assert apply_bounds(-10.0, 5.0) == -5.0
    assert apply_bounds(2.0, 5.0) == 2.0

  def test_apply_deadzone(self):
    # inside the deadzone -> zero
    assert apply_deadzone(0.4, STEER_OVERRIDE_MIN_TORQUE) == 0.0
    assert apply_deadzone(-0.4, STEER_OVERRIDE_MIN_TORQUE) == 0.0
    # outside the deadzone -> reduced by the deadzone, sign preserved
    assert apply_deadzone(1.5, STEER_OVERRIDE_MIN_TORQUE) == 1.5 - STEER_OVERRIDE_MIN_TORQUE
    assert apply_deadzone(-1.5, STEER_OVERRIDE_MIN_TORQUE) == -(1.5 - STEER_OVERRIDE_MIN_TORQUE)

  def test_get_steer_from_lat_accel_direction(self):
    # higher lateral accel demand -> larger steering angle, same sign
    small = get_steer_from_lat_accel(1.0, 10.0, VM)
    large = get_steer_from_lat_accel(2.0, 10.0, VM)
    assert large > small > 0

  # --- passthrough: feature off / not engaged ---

  def test_passthrough_when_coop_disabled(self):
    c = CoopSteeringCarController()
    out = _settle(c, _cp_sp(coop=False), _cs(steering_torque=3.0))
    assert out.steeringAngleDeg == 0.0  # input apply_angle unchanged
    assert c.angle_override == 0

  def test_passthrough_when_not_lat_active(self):
    c = CoopSteeringCarController()
    out = c.update(10.0, False, _cp_sp(coop=True), _cs(steering_torque=3.0, steering_angle=10.0), VM)
    assert out.steeringAngleDeg == 10.0
    assert out.lat_active is False
    assert c.angle_override == 0

  # --- core behavior: torque -> angle offset ---

  def test_small_torque_stays_in_deadzone(self):
    c = CoopSteeringCarController()
    _settle(c, _cp_sp(coop=True), _cs(steering_torque=0.3), frames=50)  # below MIN_TORQUE
    assert abs(c.angle_override) < 1e-6

  def test_torque_produces_offset_in_torque_direction(self):
    pos = CoopSteeringCarController()
    out_pos = _settle(pos, _cp_sp(coop=True), _cs(steering_torque=2.0))
    assert pos.angle_override > 0.0
    assert out_pos.steeringAngleDeg > 0.0

    neg = CoopSteeringCarController()
    _settle(neg, _cp_sp(coop=True), _cs(steering_torque=-2.0))
    assert neg.angle_override < 0.0

  def test_override_ramps_not_jumps(self):
    c = CoopSteeringCarController()
    cp_sp, cs = _cp_sp(coop=True), _cs(steering_torque=4.0)
    c.update(0.0, True, cp_sp, cs, VM)
    one_frame = abs(c.angle_override)
    _settle(c, cp_sp, cs)
    settled = abs(c.angle_override)
    # rate-limited: a single step is a fraction of the settled offset, not an instant jump
    assert 0.0 < one_frame < settled

  def test_override_bounded_by_steer_angle_max(self):
    c = CoopSteeringCarController()
    _settle(c, _cp_sp(coop=True), _cs(steering_torque=50.0), frames=500)  # unrealistically large torque
    assert abs(c.angle_override) <= STEER_ANGLE_MAX + 1e-6

  # --- release: no residual offset / snap-back ---

  def test_release_resets_override_to_input_angle(self):
    c = CoopSteeringCarController()
    cp_sp = _cp_sp(coop=True)
    _settle(c, cp_sp, _cs(steering_torque=3.0))
    assert c.angle_override != 0.0

    # driver lets go and lateral disengages
    out = c.update(12.0, False, cp_sp, _cs(steering_torque=0.0, steering_angle=12.0), VM)
    assert c.angle_override == 0
    assert out.steeringAngleDeg == 12.0  # returns commanded angle, no leftover override

  # --- inertia compensation (SHADOW-ONLY: FF is always computed + logged, never applied) ---

  def test_inertia_no_false_override_from_rotation_alone(self):
    # Wheel is rotating (large alpha from a rate ramp) but driver is not engaging:
    # the compensation must not manufacture a phantom intent torque that grows the override.
    # Guard: with |driver_torque| <= deadzone, tau_inertia is forced to 0.
    c = CoopSteeringCarController()
    cp_sp = _cp_sp(coop=True)
    rate = 0.0
    for _ in range(50):
      c.update(0.0, True, cp_sp, _cs(steering_torque=0.0, steering_rate_deg=rate), VM)
      rate += 2.0  # 100 deg/s^2 constant acceleration -> non-trivial raw alpha
    assert abs(c.tau_inertia_last) < 1e-9
    assert abs(c.angle_override) < 1e-9

  def test_inertia_noop_at_steady_state(self):
    # Above-deadzone driver torque with zero wheel rotation: alpha settles to 0 so tau_inertia -> 0,
    # and the override is the plain torque->angle baseline.
    c = CoopSteeringCarController()
    _settle(c, _cp_sp(coop=True), _cs(steering_torque=2.0))
    assert abs(c.tau_inertia_last) < 1e-9
    assert c.angle_override > 0.0

  def test_ff_logged_but_not_applied(self):
    # Shadow-only: with the wheel accelerating under above-deadzone driver torque, the FF is computed
    # and logged (tau_inertia / alpha nonzero), but it does NOT change the applied override -- the
    # override matches an otherwise-identical run with no wheel rotation (no FF influence on steering).
    c_rot = CoopSteeringCarController()
    c_still = CoopSteeringCarController()
    rate = 0.0
    for _ in range(20):
      c_rot.update(0.0, True, _cp_sp(coop=True), _cs(steering_torque=2.0, steering_rate_deg=rate), VM)
      c_still.update(0.0, True, _cp_sp(coop=True), _cs(steering_torque=2.0, steering_rate_deg=0.0), VM)
      rate += 5.0  # +250 deg/s^2 (~4.4 rad/s^2) sustained alpha so the FF is non-trivial
    assert abs(c_rot.tau_inertia_last) > 0.0   # FF computed + logged
    assert abs(c_rot.alpha_filt_last) > 0.0
    assert c_rot.angle_override > 0.0
    assert abs(c_rot.angle_override - c_still.angle_override) < 1e-6  # FF not applied to steering

  def test_inertia_engagement_no_spike(self):
    # Pre-engage the wheel is already rotating fast. After engaging, the differentiator must not
    # see a spurious (current_rate - 0) / dt spike on the first frame -- reset_override_state seeds
    # prev_steering_rate_deg with the current rate and re-arms the filter to snap on first sample.
    c = CoopSteeringCarController()
    cp_sp = _cp_sp(coop=True)
    c.update(0.0, False, cp_sp, _cs(steering_torque=2.0, steering_rate_deg=20.0), VM)
    c.update(0.0, True, cp_sp, _cs(steering_torque=2.0, steering_rate_deg=20.0), VM)
    # No differentiator spike: tau_inertia is well below the clamp on the engagement frame.
    assert abs(c.tau_inertia_last) < 0.1

  def test_inertia_clamp_protects_against_runaway_alpha(self):
    # Extreme alpha (stale-then-jump pattern) must clamp the logged tau_inertia at
    # STEER_INERTIA_TORQUE_LIMIT so a sensor glitch can't blow up the FF telemetry.
    c = CoopSteeringCarController()
    cp_sp = _cp_sp(coop=True)
    # Drive the filter into a steady state first so it is initialized
    for _ in range(5):
      c.update(0.0, True, cp_sp, _cs(steering_torque=2.0, steering_rate_deg=0.0), VM)
    # Jump the rate: huge alpha
    c.update(0.0, True, cp_sp, _cs(steering_torque=2.0, steering_rate_deg=500.0), VM)
    assert abs(c.tau_inertia_last) <= STEER_INERTIA_TORQUE_LIMIT + 1e-9

  # --- field-tunable inertia J (TeslaCoopSteeringInertiaJ param) -- scales the logged FF only ---

  def test_inertia_j_param_default_when_unset(self):
    # J param unset (0.0) -> the module default STEER_INERTIA_J is used.
    c = CoopSteeringCarController()
    c.update(0.0, True, _cp_sp(coop=True, inertia_j=0.0),
             _cs(steering_torque=2.0, steering_rate_deg=10.0), VM)
    assert abs(c.inertia_j_used - STEER_INERTIA_J) < 1e-9

  def test_j_param_scales_logged_ff_only(self):
    # Larger J -> larger logged inertial torque (|tau_inertia|) and matching inertia_j_used, but
    # shadow-only means the applied override is identical regardless of J.
    def run(j):
      c = CoopSteeringCarController()
      rate = 0.0
      for _ in range(20):
        c.update(0.0, True, _cp_sp(coop=True, inertia_j=j),
                 _cs(steering_torque=2.0, steering_rate_deg=rate), VM)
        rate += 5.0
      return c.angle_override, c.inertia_j_used, abs(c.tau_inertia_last)
    small_ovr, small_j, small_ff = run(0.02)
    large_ovr, large_j, large_ff = run(0.15)
    assert abs(small_j - 0.02) < 1e-9 and abs(large_j - 0.15) < 1e-9
    assert large_ff > small_ff > 0.0          # larger J -> larger logged FF
    assert abs(small_ovr - large_ovr) < 1e-6  # but the applied override is unaffected (shadow-only)
    assert small_ovr > 0.0

  def test_inertia_j_param_clamped_to_safe_range(self):
    # Out-of-range param J is hard-clamped so a bad value can never blow up the FF.
    c_hi = CoopSteeringCarController()
    c_hi.update(0.0, True, _cp_sp(coop=True, inertia_j=10.0),
                _cs(steering_torque=2.0, steering_rate_deg=10.0), VM)
    assert abs(c_hi.inertia_j_used - STEER_INERTIA_J_MAX) < 1e-9
    c_neg = CoopSteeringCarController()
    c_neg.update(0.0, True, _cp_sp(coop=True, inertia_j=-1.0),
                 _cs(steering_torque=2.0, steering_rate_deg=10.0), VM)
    assert c_neg.inertia_j_used == 0.0

  # --- rate gain: away/center gains collapsed to one symmetric limit ---

  def test_symmetric_ramp_no_directional_asymmetry(self):
    # + and - torque of equal magnitude must produce exact mirror-image override trajectories, frame by
    # frame -- proving the ramp has no directional (away-vs-center) asymmetry after the collapse.
    cp_sp = _cp_sp(coop=True)
    pos, neg = CoopSteeringCarController(), CoopSteeringCarController()
    for _ in range(60):
      p = pos.update(0.0, True, cp_sp, _cs(steering_torque=1.5, v_ego=10.0), VM).steeringAngleDeg
      n = neg.update(0.0, True, cp_sp, _cs(steering_torque=-1.5, v_ego=10.0), VM).steeringAngleDeg
      assert abs(p + n) < 1e-6

  # --- high-speed behavior (all legacy tests use v_ego = 5) ---

  def _check_settles_to_vm_predicted_offset_at_speed(self, v_ego):
    # The settled override tracks the vehicle-model torque->angle oracle (NOT literal 1/v^2 -- the slip
    # term makes it deviate ~26% by 30 m/s). gain = get_override_torque_to_angle(v, VM, MAX_LAT_ACCEL).
    cp_sp = _cp_sp(coop=True)
    torque = 1.5
    out = _settle(CoopSteeringCarController(), cp_sp, _cs(steering_torque=torque, v_ego=v_ego), frames=500)
    gain = get_override_torque_to_angle(v_ego, VM, STEER_OVERRIDE_MAX_LAT_ACCEL)
    expected = apply_deadzone(torque, STEER_OVERRIDE_MIN_TORQUE) * gain
    assert _approx(out.steeringAngleDeg, expected, rel=0.03, abs_tol=0.5), (v_ego, out.steeringAngleDeg, expected)

  def test_settles_to_vm_predicted_offset_at_5_mps(self):
    self._check_settles_to_vm_predicted_offset_at_speed(5.0)

  def test_settles_to_vm_predicted_offset_at_15_mps(self):
    self._check_settles_to_vm_predicted_offset_at_speed(15.0)

  def test_settles_to_vm_predicted_offset_at_30_mps(self):
    self._check_settles_to_vm_predicted_offset_at_speed(30.0)

  def _check_release_returns_to_zero_at_speed(self, v_ego):
    # Torque -> 0 with lat_active still True: the override unwinds back to ~0 at every speed.
    cp_sp = _cp_sp(coop=True)
    c = CoopSteeringCarController()
    _settle(c, cp_sp, _cs(steering_torque=2.0, v_ego=v_ego), frames=300)
    assert abs(c.angle_override) > 0.0
    out = _settle(c, cp_sp, _cs(steering_torque=0.0, v_ego=v_ego), frames=500)
    assert abs(out.steeringAngleDeg) < 0.5, (v_ego, out.steeringAngleDeg)

  def test_release_returns_to_zero_at_5_mps(self):
    self._check_release_returns_to_zero_at_speed(5.0)

  def test_release_returns_to_zero_at_15_mps(self):
    self._check_release_returns_to_zero_at_speed(15.0)

  def test_release_returns_to_zero_at_30_mps(self):
    self._check_release_returns_to_zero_at_speed(30.0)

  # --- standstill hold + pull-away unwind (first comma 4 drive: offsets up to 19 deg held across stops, 64 s in total) ---

  def _hold_at_standstill(self, v_hold=0.0):
    cp_sp = _cp_sp(coop=True)
    c = CoopSteeringCarController()
    _settle(c, cp_sp, _cs(steering_torque=2.0, v_ego=v_hold), frames=300)
    held = c.angle_override
    assert abs(held) > 1.0
    _settle(c, cp_sp, _cs(steering_torque=0.0, v_ego=v_hold), frames=500)   # hands off, still (nearly) stopped
    return c, cp_sp, held

  def test_release_at_standstill_holds_the_override(self):
    # Stopped, a released override is HELD (no centering pull), not unwound: the wheel stays where the driver left it.
    # Also at the small +/- speeds the speed estimate reads around a stop, i.e. the whole |vEgo| <= 0.1 m/s band.
    for v in (0.0, 0.08, -0.08):
      with self.subTest(v_ego=v):
        c, _, held = self._hold_at_standstill(v)
        assert c.angle_override == held, (v, c.angle_override, held)

  def test_release_just_above_the_standstill_band_unwinds(self):
    c, cp_sp, held = self._hold_at_standstill()
    _settle(c, cp_sp, _cs(steering_torque=0.0, v_ego=0.15), frames=10)
    assert abs(c.angle_override) < abs(held), (c.angle_override, held)

  def test_pull_away_after_standstill_hold_unwinds_with_the_low_speed_time_constant(self):
    # Moving again, the held offset decays geometrically: each frame by DELTA_GAIN_LIMIT * DT / k, where k = 180 deg/Nm
    # below ~3.3 m/s (the STEER_ANGLE_MAX clamp), i.e. tau = k / 125 = 1.44 s = 72 frames.
    c, cp_sp, held = self._hold_at_standstill()
    k = get_override_torque_to_angle(1.0, VM, STEER_OVERRIDE_MAX_LAT_ACCEL)
    assert _approx(k, STEER_OVERRIDE_TARGET_ANGLE_MAX / STEER_OVERRIDE_TORQUE_RANGE, rel=1e-9)
    per_frame = 1.0 - STEER_OVERRIDE_DELTA_GAIN_LIMIT * DT_LAT_CTRL / k
    tau_frames = round(k / STEER_OVERRIDE_DELTA_GAIN_LIMIT / DT_LAT_CTRL)
    assert tau_frames == 72
    for n in (1, tau_frames, tau_frames):                                     # cumulative: 1, 73, 145 frames
      before = c.angle_override
      _settle(c, cp_sp, _cs(steering_torque=0.0, v_ego=1.0), frames=n)
      assert _approx(c.angle_override, before * per_frame ** n, rel=1e-9), (n, c.angle_override, before * per_frame ** n)
    out = _settle(c, cp_sp, _cs(steering_torque=0.0, v_ego=1.0), frames=6 * tau_frames)
    assert abs(out.steeringAngleDeg) < 0.5, out.steeringAngleDeg

  # --- speed-dependent max-offset envelope ---

  def test_offset_envelope_monotone_nonincreasing(self):
    # At max torque, the settled offset is largest at the 1 m/s floor and monotone NON-increasing with
    # speed (the 360-deg clip pins the gain flat below ~3.3 m/s -> assert non-strict), never exceeding the
    # target-angle cap.
    cp_sp = _cp_sp(coop=True)
    speeds = [1.0, 2.0, 3.0, 4.0, 5.0, 8.0, 12.0, 20.0, 30.0, 40.0]
    offsets = [_settle(CoopSteeringCarController(), cp_sp, _cs(steering_torque=3.0, v_ego=v), frames=600).steeringAngleDeg
               for v in speeds]
    assert offsets[0] == max(offsets)                       # largest at the floor
    for a, b in zip(offsets, offsets[1:], strict=False):
      assert b <= a + 1e-6                                  # non-increasing (flat region below ~3.3 m/s)
    assert all(o <= STEER_OVERRIDE_TARGET_ANGLE_MAX + 1e-6 for o in offsets)

  # --- interaction with a MOVING planner (the double-count / same-direction-subtraction branch) ---

  def test_moving_planner_same_dir_subtracts_opposite_keeps_authority(self):
    # Planner moving the SAME way as the override -> its delta is subtracted (no double-count) so the
    # accumulated override is smaller than with a still planner. Planner moving OPPOSITE -> the override
    # grows against the planner during the transient (dzid26's opposing-consume branch; see
    # test_moving_planner_opposite_grows_override_transient), but both converge to the same torque->angle
    # target, so at STEADY STATE the opposing-planner override matches the still-planner baseline. The
    # consume branch is dormant once the slew is ~0. Never sign-flips.
    cp_sp = _cp_sp(coop=True)
    still = CoopSteeringCarController()
    _settle(still, cp_sp, _cs(steering_torque=1.5, v_ego=8.0), frames=60)
    same = _run_moving_planner(cp_sp, 1.5, 8.0, +0.1, 60)
    opp = _run_moving_planner(cp_sp, 1.5, 8.0, -0.1, 60)
    assert same.angle_override >= 0.0                                      # never sign-flipped
    assert same.angle_override < still.angle_override                     # same-dir planner suppresses it
    assert _approx(opp.angle_override, still.angle_override, rel=0.01)  # opposite -> same settled target

  def test_moving_planner_opposite_grows_override_transient(self):
    # dzid26's opposing-consume branch (503af9e/b67ee8f): while the override is still ramping
    # (slew_step != 0), a planner moving OPPOSITE the override GROWS it -- the override pushes back
    # against the planner, scaled by driver effort -- whereas a same-direction planner subtracts. The
    # ordering opp > still > same holds throughout the transient window.
    cp_sp = _cp_sp(coop=True)
    frames = 10  # transient: the override has not settled yet
    still = CoopSteeringCarController()
    _settle(still, cp_sp, _cs(steering_torque=1.5, v_ego=8.0), frames=frames)
    opp = _run_moving_planner(cp_sp, 1.5, 8.0, -0.1, frames)
    same = _run_moving_planner(cp_sp, 1.5, 8.0, +0.1, frames)
    assert opp.angle_override > still.angle_override > same.angle_override > 0.0

  def test_adjust_slew_for_planner_opposing_consume_magnitude(self):
    # Exact magnitude of the opposing consume: for opposite-signed slew and planner step the slew grows
    # by driver_effort * apply_angle_step, driver_effort = |override_torque| / STEER_OVERRIDE_TORQUE_RANGE.
    slew, step, override_torque = 0.5, -0.2, 1.0   # opposite signs -> the opposing branch (direction < 0)
    out = CoopSteeringCarController.adjust_slew_for_planner(slew, step, override_torque)
    driver_effort = abs(override_torque) / STEER_OVERRIDE_TORQUE_RANGE
    assert _approx(out, slew - driver_effort * step)  # grows: 0.5 - 0.5*(-0.2) = 0.6
    assert out > slew
    # same-direction (both positive) subtracts the overlap instead of growing
    assert CoopSteeringCarController.adjust_slew_for_planner(0.5, +0.2, override_torque) < 0.5

  def test_moving_planner_reversal_keeps_override_continuous(self):
    # Across a planner direction reversal the double-count subtraction toggles on/off; because it is
    # bounded by abs(override_delta) the override never steps (stays continuous).
    cp_sp = _cp_sp(coop=True)
    c = CoopSteeringCarController()
    a, prev, max_jump = 0.0, 0.0, 0.0
    step = +0.2
    for i in range(60):
      if i == 30:
        step = -0.2
      a += step
      c.update(a, True, cp_sp, _cs(steering_torque=1.2, v_ego=10.0), VM)
      max_jump = max(max_jump, abs(c.angle_override - prev))
      prev = c.angle_override
    assert max_jump <= CoopSteeringCarControllerParams.ANGLE_LIMITS.MAX_ANGLE_RATE + 1e-6

  # --- engage/disengage transitions (the resume rate limiter) ---

  def test_resume_ramp_acceleration_builds(self):
    # On re-engage with a jumping planner angle and no driver torque, the resume rate limiter caps the
    # first-frame angle change to RAMP_RATE * DT^2 (~0.12 deg) and the allowed step accelerates each frame.
    cp_sp = _cp_sp(coop=True)
    c = CoopSteeringCarController()
    c.update(0.0, False, cp_sp, _cs(steering_torque=0.0), VM)  # inactive: baseline the limiter at 0
    steps, prev = [], 0.0
    for _ in range(5):
      out = c.update(30.0, True, cp_sp, _cs(steering_torque=0.0), VM)
      steps.append(out.steeringAngleDeg - prev)
      prev = out.steeringAngleDeg
    first = STEER_RESUME_RATE_LIMIT_RAMP_RATE * DT_LAT_CTRL ** 2
    assert _approx(steps[0], first, abs_tol=1e-6)            # ~0.12 deg, not 30
    for a, b in zip(steps, steps[1:], strict=False):
      assert b > a - 1e-9                                     # accelerating (step grows each frame)

  def test_engage_with_residual_torque_ramps_via_override_limiter(self):
    # Engaging with above-deadzone torque (apply_angle held) ramps the override -- the first-frame step is
    # a fraction of the settled target, bounded by the override limiter, not a jump.
    cp_sp = _cp_sp(coop=True)
    c = CoopSteeringCarController()
    c.update(0.0, False, cp_sp, _cs(steering_torque=1.5), VM)  # inactive
    c.update(0.0, True, cp_sp, _cs(steering_torque=1.5), VM)   # engage
    one_frame = abs(c.angle_override)
    settled = _settle(CoopSteeringCarController(), cp_sp, _cs(steering_torque=1.5), frames=300).steeringAngleDeg
    assert 0.0 < one_frame < abs(settled)

  def test_disengage_resets_override_same_call(self):
    # lat_active dropping mid-override zeroes the override IN THE SAME update() call (not next frame) and
    # returns the raw passthrough angle.
    cp_sp = _cp_sp(coop=True)
    c = CoopSteeringCarController()
    _settle(c, cp_sp, _cs(steering_torque=3.0))
    assert c.angle_override != 0.0
    out = c.update(8.0, False, cp_sp, _cs(steering_torque=3.0, steering_angle=8.0), VM)
    assert out.steeringAngleDeg == 8.0
    assert c.angle_override == 0

  def test_resume_ramp_bypassed_while_inactive(self):
    # While inactive the resume limiter is bypassed: a passthrough angle is unramped (a full jump is fine).
    cp_sp = _cp_sp(coop=True)
    c = CoopSteeringCarController()
    out = c.update(45.0, False, cp_sp, _cs(steering_torque=0.0, steering_angle=45.0), VM)
    assert out.steeringAngleDeg == 45.0
