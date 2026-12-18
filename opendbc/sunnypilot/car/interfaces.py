"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import json
import os
import numpy as np
from typing import NamedTuple
from collections.abc import Callable

from opendbc.car import structs
from opendbc.car.can_definitions import CanRecvCallable, CanSendCallable
from opendbc.car.chrysler.values import ChryslerFlags
from opendbc.car.ford.values import FordFlags
from opendbc.car.gm.values import GMFlags
from opendbc.car.honda.values import HondaFlags
from opendbc.car.hyundai.values import HyundaiFlags
from opendbc.car.subaru.values import SubaruFlags
from opendbc.car.toyota.values import ToyotaFlags, ToyotaSafetyFlags
from opendbc.car.volkswagen.values import VolkswagenFlags
from opendbc.sunnypilot.car.hyundai.enable_radar_tracks import enable_radar_tracks as hyundai_enable_radar_tracks
from opendbc.sunnypilot.car.hyundai.longitudinal.helpers import LongitudinalTuningType
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP
from opendbc.sunnypilot.car.rivian.values import RivianFlagsSP
from opendbc.sunnypilot.car.subaru.values_ext import SubaruFlagsSP, SubaruSafetyFlagsSP
from opendbc.sunnypilot.car.tesla.values import MadsScreenButtonType, ScrollTiltFunction, TeslaFlagsSP, TeslaSafetyFlagsSP
from opendbc.sunnypilot.car.toyota.values import ToyotaFlagsSP, ToyotaSafetyFlagsSP


class LatControlInputs(NamedTuple):
  lateral_acceleration: float
  roll_compensation: float
  vego: float
  aego: float


TorqueFromLateralAccelCallbackTypeTorqueSpace = Callable[[LatControlInputs, structs.CarParams.LateralTorqueTuning, bool], float]


class CarInterfaceBaseSP:
  @staticmethod
  def torque_from_lateral_accel_linear_in_torque_space(latcontrol_inputs: LatControlInputs, torque_params: structs.CarParams.LateralTorqueTuning,
                                                        gravity_adjusted: bool) -> float:
    # The default is a linear relationship between torque and lateral acceleration (accounting for road roll and steering friction)
    return latcontrol_inputs.lateral_acceleration / float(torque_params.latAccelFactor)

  def torque_from_lateral_accel_in_torque_space(self) -> TorqueFromLateralAccelCallbackTypeTorqueSpace:
    return self.torque_from_lateral_accel_linear_in_torque_space


class NanoFFModel:
  def __init__(self, weights_loc: str, platform: str):
    self.weights_loc = weights_loc
    self.platform = platform
    self.load_weights(platform)

  def load_weights(self, platform: str):
    with open(self.weights_loc) as fob:
      self.weights = {k: np.array(v) for k, v in json.load(fob)[platform].items()}

  def relu(self, x: np.ndarray):
    return np.maximum(0.0, x)

  def forward(self, x: np.ndarray):
    assert x.ndim == 1
    x = (x - self.weights['input_norm_mat'][:, 0]) / (self.weights['input_norm_mat'][:, 1] - self.weights['input_norm_mat'][:, 0])
    x = self.relu(np.dot(x, self.weights['w_1']) + self.weights['b_1'])
    x = self.relu(np.dot(x, self.weights['w_2']) + self.weights['b_2'])
    x = self.relu(np.dot(x, self.weights['w_3']) + self.weights['b_3'])
    x = np.dot(x, self.weights['w_4']) + self.weights['b_4']
    return x

  def predict(self, x: list[float], do_sample: bool = False):
    x = self.forward(np.array(x))
    if do_sample:
      pred = np.random.laplace(x[0], np.exp(x[1]) / self.weights['temperature'])
    else:
      pred = x[0]
    pred = pred * (self.weights['output_norm_mat'][1] - self.weights['output_norm_mat'][0]) + self.weights['output_norm_mat'][0]
    return pred


# upstream detects BSM per brand into each brand's HAS_BSM flag
BSM_FLAGS = {
  "chrysler": ChryslerFlags.HAS_BSM,
  "ford": FordFlags.HAS_BSM,
  "gm": GMFlags.HAS_BSM,
  "honda": HondaFlags.HAS_BSM,
  "hyundai": HyundaiFlags.HAS_BSM,
  "subaru": SubaruFlags.HAS_BSM,
  "toyota": ToyotaFlags.HAS_BSM,
  "volkswagen": VolkswagenFlags.HAS_BSM,
}


def has_bsm(CP: structs.CarParams, CP_SP: structs.CarParamsSP | None) -> bool:
  if CP.brand == "tesla":
    return True
  if CP.brand == "rivian":
    return CP_SP is not None and bool(CP_SP.flags & RivianFlagsSP.LONGITUDINAL_HARNESS_UPGRADE)
  if CP.brand == "toyota" and CP_SP is not None and bool(CP_SP.flags & ToyotaFlagsSP.ENHANCED_BSM):
    return True
  return CP.brand in BSM_FLAGS and bool(CP.flags & BSM_FLAGS[CP.brand])


def setup_interfaces(CI, CP: structs.CarParams, CP_SP: structs.CarParamsSP,
                     params_list: list[dict[str, str]] | None = None,
                     can_recv: CanRecvCallable | None = None, can_send: CanSendCallable | None = None) -> None:
  if params_list is None:
    params_list = []

  params_dict = {k: v for param in params_list for k, v in param.items()}

  _initialize_custom_longitudinal_tuning(CI, CP, CP_SP, params_dict)
  _initialize_coop_steering(CP, CP_SP, params_dict)
  _initialize_tesla_mads_screen_button(CP, CP_SP, params_dict)
  _initialize_tesla_scroll_tilt(CP, CP_SP, params_dict)
  _initialize_radar_tracks(CP, CP_SP, can_recv, can_send)
  _initialize_stop_and_go(CP, CP_SP, params_dict)
  _initialize_toyota(CP, CP_SP, params_dict)


def _initialize_custom_longitudinal_tuning(CI, CP: structs.CarParams, CP_SP: structs.CarParamsSP,
                                           params_dict: dict[str, str]) -> None:

  # Hyundai Custom Longitudinal Tuning
  if CP.brand == 'hyundai':
    hyundai_longitudinal_tuning = int(params_dict.get("HyundaiLongitudinalTuning", 0))
    if hyundai_longitudinal_tuning == LongitudinalTuningType.DYNAMIC:
      CP_SP.flags |= HyundaiFlagsSP.LONG_TUNING_DYNAMIC.value
    if hyundai_longitudinal_tuning == LongitudinalTuningType.PREDICTIVE:
      CP_SP.flags |= HyundaiFlagsSP.LONG_TUNING_PREDICTIVE.value

  _ = CI.get_longitudinal_tuning_sp(CP, CP_SP)


def _initialize_coop_steering(CP: structs.CarParams, CP_SP: structs.CarParamsSP,
                              params_dict: dict[str, str]) -> None:
  if CP.brand == 'tesla':
    coop_steering = int(params_dict.get("TeslaCoopSteering", 0)) == 1
    if coop_steering:
      CP_SP.flags |= TeslaFlagsSP.COOP_STEERING.value
      # Inertia FF is shadow-only: always computed + logged off this J, never applied to steering.
      CP_SP.teslaCoopSteeringInertiaJ = float(params_dict.get("TeslaCoopSteeringInertiaJ", 0.0))


def _initialize_tesla_mads_screen_button(CP: structs.CarParams, CP_SP: structs.CarParamsSP,
                                         params_dict: dict[str, str]) -> None:
  if CP.brand == 'tesla' and CP_SP.flags & TeslaFlagsSP.HAS_VEHICLE_BUS:
    selection = int(params_dict.get("TeslaMadsScreenButton", MadsScreenButtonType.OFF))
    if selection == MadsScreenButtonType.THREE_FINGER:
      CP_SP.flags |= TeslaFlagsSP.MADS_SCREEN_BUTTON_3_FINGER.value
      CP_SP.safetyParam |= TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_3_FINGER
    elif selection == MadsScreenButtonType.FOUR_FINGER:
      CP_SP.flags |= TeslaFlagsSP.MADS_SCREEN_BUTTON_4_FINGER.value
      CP_SP.safetyParam |= TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_4_FINGER
    elif selection == MadsScreenButtonType.FIVE_FINGER:
      CP_SP.flags |= TeslaFlagsSP.MADS_SCREEN_BUTTON_5_FINGER.value
      CP_SP.safetyParam |= TeslaSafetyFlagsSP.MADS_SCREEN_BUTTON_5_FINGER
    # selection == MadsScreenButtonType.OFF: leave both clear -> panda holds the button UNAVAILABLE


# VTB: the right scroll-wheel tilt, per click: (param, function when the param is absent, CP_SP.flags bit per function,
# the panda's safetyParam bit for MADS)
TESLA_SCROLL_TILT_CLICKS = (
  ("TeslaRightScrollTiltLeft", ScrollTiltFunction.PERSONALITY,
   TeslaFlagsSP.TILT_LEFT_PERSONALITY, TeslaFlagsSP.TILT_LEFT_MADS, TeslaSafetyFlagsSP.MADS_TILT_LEFT),
  ("TeslaRightScrollTiltRight", ScrollTiltFunction.MADS,
   TeslaFlagsSP.TILT_RIGHT_PERSONALITY, TeslaFlagsSP.TILT_RIGHT_MADS, TeslaSafetyFlagsSP.MADS_TILT_RIGHT),
)


def _scroll_tilt_function(params_dict: dict[str, str], param: str, default: int) -> int:
  """The param's ordinal; its default when the param is absent, and OFF when it is unparsable or out of range"""
  if param not in params_dict:
    return default
  try:
    function = int(params_dict[param])
  except (TypeError, ValueError):
    return ScrollTiltFunction.OFF
  return function if function in (ScrollTiltFunction.PERSONALITY, ScrollTiltFunction.MADS) else ScrollTiltFunction.OFF


def _mads_enabled(params_dict: dict[str, str]) -> bool:
  """The Mads param (openpilot passes a bool): on when absent, its default, and off only when it reads as 0 / false"""
  return str(params_dict.get("Mads", True)).strip().lower() not in ("0", "false")


def _initialize_tesla_scroll_tilt(CP: structs.CarParams, CP_SP: structs.CarParamsSP,
                                  params_dict: dict[str, str]) -> None:
  """VTB: maps each right scroll-wheel tilt click to its function. The openpilot flags (read by carstate_ext) and the
  panda's MADS bits are set here together, from the same car start, so the two sides can never disagree on which
  clicks are a MADS button: an openpilot MADS toggle the panda did not see is a controlsMismatchLateral storm. The tilt
  is read from VCLEFT_switchStatus on the vehicle bus, so a car without it in its fingerprint gets no tilt function
  (the panda would otherwise wait for a message that never comes and refuse controls). With MADS off (the Mads param)
  a click mapped to MADS gets no function either: there is no MADS to toggle, and the 0x3C2 RX check a MADS click arms
  in the panda could then only cost a full disengagement for a button that does nothing."""
  if CP.brand != 'tesla' or not CP_SP.flags & TeslaFlagsSP.HAS_VEHICLE_BUS or not CP_SP.flags & TeslaFlagsSP.HAS_SWC_STATUS:
    return
  mads_enabled = _mads_enabled(params_dict)
  for param, default, personality_flag, mads_flag, mads_safety_flag in TESLA_SCROLL_TILT_CLICKS:
    function = _scroll_tilt_function(params_dict, param, default)
    if function == ScrollTiltFunction.MADS and not mads_enabled:
      function = ScrollTiltFunction.OFF
    if function == ScrollTiltFunction.PERSONALITY:
      CP_SP.flags |= personality_flag.value
    elif function == ScrollTiltFunction.MADS:
      CP_SP.flags |= mads_flag.value
      CP_SP.safetyParam |= mads_safety_flag


def _initialize_radar_tracks(CP: structs.CarParams, CP_SP: structs.CarParamsSP,
                             can_recv: CanRecvCallable | None = None, can_send: CanSendCallable | None = None) -> None:
  if can_recv is None or can_send is None or os.environ.get("REPLAY"):
    return

  if CP.brand == 'hyundai':
    if CP.flags & HyundaiFlags.MANDO_RADAR and (CP.radarUnavailable or CP_SP.flags & HyundaiFlagsSP.ENHANCED_SCC):
      tracks_enabled = hyundai_enable_radar_tracks(can_recv, can_send, bus=0, addr=0x7d0)
      CP.radarUnavailable = not tracks_enabled


def _initialize_stop_and_go(CP: structs.CarParams, CP_SP: structs.CarParamsSP, params_dict: dict[str, str]) -> None:
  if CP.brand == 'subaru' and not CP.flags & (SubaruFlags.GLOBAL_GEN2 | SubaruFlags.HYBRID):
    stop_and_go = int(params_dict.get("SubaruStopAndGo", 0)) == 1
    stop_and_go_manual_parking_brake = int(params_dict.get("SubaruStopAndGoManualParkingBrake", 0)) == 1

    if stop_and_go:
      CP_SP.flags |= SubaruFlagsSP.STOP_AND_GO.value
    if stop_and_go_manual_parking_brake:
      CP_SP.flags |= SubaruFlagsSP.STOP_AND_GO_MANUAL_PARKING_BRAKE.value
    if stop_and_go or stop_and_go_manual_parking_brake:
      CP_SP.safetyParam |= SubaruSafetyFlagsSP.STOP_AND_GO


def _initialize_toyota(CP: structs.CarParams, CP_SP: structs.CarParamsSP, params_dict: dict[str, str]) -> None:
  if CP.brand == 'toyota':
    toyota_stock_long = int(params_dict.get("ToyotaEnforceStockLongitudinal", 0)) == 1
    toyota_stop_and_go_hack = int(params_dict.get("ToyotaStopAndGoHack", 0)) == 1
    toyota_enhanced_bsm = int(params_dict.get("ToyotaEnhancedBsm", 0)) == 1
    toyota_tss2_smooth = int(params_dict.get("ToyotaTSS2Smooth", 0)) == 1

    if toyota_stock_long:
      CP_SP.flags |= ToyotaFlagsSP.STOCK_LONGITUDINAL.value
      CP.alphaLongitudinalAvailable = False
      CP.openpilotLongitudinalControl = False
      CP.safetyConfigs[0].safetyParam |= ToyotaSafetyFlags.STOCK_LONGITUDINAL.value

    if toyota_stop_and_go_hack and CP.openpilotLongitudinalControl:
      CP_SP.flags |= ToyotaFlagsSP.STOP_AND_GO_HACK.value

    if toyota_enhanced_bsm and not CP.flags & ToyotaFlags.SECOC:
      CP_SP.flags |= ToyotaFlagsSP.ENHANCED_BSM.value
      CP_SP.safetyParam |= ToyotaSafetyFlagsSP.ENHANCED_BSM

    if toyota_tss2_smooth and CP.flags & ToyotaFlags.TSS2 and CP.openpilotLongitudinalControl:
      CP_SP.flags |= ToyotaFlagsSP.TSS2_SMOOTH.value
