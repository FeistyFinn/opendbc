import unittest

from opendbc.car import gen_empty_fingerprint
from opendbc.car.tesla.interface import CarInterface
from opendbc.car.tesla.values import CAR
from opendbc.sunnypilot.car.tesla.values import TeslaFlagsSP, TeslaSafetyFlagsSP


class TestTeslaVehicleBusFingerprint(unittest.TestCase):
  """sunnypilot reads UI_status2 (0x3DF) on the vehicle bus (bus 1, the deprecated Tesla harness), and VTB reads the
  steering wheel switches (VCLEFT_switchStatus, 0x3C2) there too. Each is detected from the fingerprint alone"""

  def _params_sp(self, platform, vehicle_bus_addrs):
    fingerprint = gen_empty_fingerprint()
    for addr in vehicle_bus_addrs:
      fingerprint[1][addr] = 8
    fingerprint[0][0x3C2] = 8  # on any other bus it is not the vehicle bus
    fingerprint[2][0x3C2] = 8
    CP = CarInterface.get_params(platform, fingerprint, [], False, False, False)
    return CarInterface.get_params_sp(CP, platform, fingerprint, [], False, False, False)

  def test_switch_status_from_the_fingerprint(self):
    for platform in CAR:
      for vehicle_bus_addrs in ((), (0x3DF,), (0x3C2,), (0x3DF, 0x3C2)):
        with self.subTest(platform=platform, vehicle_bus_addrs=vehicle_bus_addrs):
          CP_SP = self._params_sp(platform, vehicle_bus_addrs)
          self.assertEqual(0x3DF in vehicle_bus_addrs, bool(CP_SP.flags & TeslaFlagsSP.HAS_VEHICLE_BUS))
          self.assertEqual(0x3C2 in vehicle_bus_addrs, bool(CP_SP.flags & TeslaFlagsSP.HAS_SWC_STATUS))
          # the switch status alone sets nothing for the panda: a tilt mapped to MADS does, at car start
          self.assertEqual(TeslaSafetyFlagsSP.HAS_VEHICLE_BUS if 0x3DF in vehicle_bus_addrs else 0, CP_SP.safetyParam)

  def test_switch_status_must_be_8_bytes(self):
    """The panda's 0x3C2 RX check (TESLA_SWC_ADDR_CHECK) matches the length too: a switch status of any other length
    would never satisfy it, and a tilt mapped to MADS would then lock out controls for the whole drive. So only an
    8-byte 0x3C2 (the DBC length) counts"""
    for length in (0, 1, 7, 9, 64):
      with self.subTest(length=length):
        fingerprint = gen_empty_fingerprint()
        fingerprint[1][0x3DF] = 8
        fingerprint[1][0x3C2] = length
        CP = CarInterface.get_params(CAR.TESLA_MODEL_3, fingerprint, [], False, False, False)
        CP_SP = CarInterface.get_params_sp(CP, CAR.TESLA_MODEL_3, fingerprint, [], False, False, False)
        self.assertTrue(CP_SP.flags & TeslaFlagsSP.HAS_VEHICLE_BUS)
        self.assertFalse(CP_SP.flags & TeslaFlagsSP.HAS_SWC_STATUS)


if __name__ == "__main__":
  unittest.main()
