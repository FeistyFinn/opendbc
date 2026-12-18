"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import unittest

from opendbc.sunnypilot.car.tesla.values import TeslaSafetyFlagsSP


class TestTeslaSafetyFlagsSP(unittest.TestCase):
  def test_flags_are_distinct_single_bits(self):
    """TeslaSafetyFlagsSP is a plain class, not an IntFlag: two flags on the same bit would just compare equal, and the
    panda would read one config as the other. Each flag must be its own bit, below the sign bit of the Int16
    CarParamsSP.safetyParam that carries them to the panda."""
    flags = {name: value for name, value in vars(TeslaSafetyFlagsSP).items() if not name.startswith("_")}
    self.assertGreaterEqual(len(flags), 6)
    for name, value in flags.items():
      with self.subTest(flag=name):
        self.assertIsInstance(value, int)
        self.assertGreater(value, 0)
        self.assertEqual(0, value & (value - 1), f"{name}={value:#x} is not a single bit")
        self.assertLessEqual(value, 1 << 14, f"{name}={value:#x} reaches the Int16 sign bit")
    self.assertEqual(len(flags), len(set(flags.values())), f"flags share a bit: {flags}")

  def test_tilt_bits_clear_of_upstream(self):
    """VTB DIVERGENCE: the tilt bits sit high, so upstream's next allocations (16, 32) can't land on them. tesla.h
    reads these exact values (TESLA_PARAM_SP_MADS_TILT_LEFT / _RIGHT)."""
    self.assertEqual(0x1000, TeslaSafetyFlagsSP.MADS_TILT_LEFT)
    self.assertEqual(0x2000, TeslaSafetyFlagsSP.MADS_TILT_RIGHT)


if __name__ == "__main__":
  unittest.main()
