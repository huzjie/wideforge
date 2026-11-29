import unittest
from wideforge.hardware import (HardwareProfile, ascend_910c, nvidia_h100,
                                nvidia_a100, get_hardware)
from wideforge.errors import HardwareError


class TestHardware(unittest.TestCase):
    def test_ascend_profile(self):
        hw = ascend_910c()
        self.assertEqual(hw.name, "ascend-910c")
        self.assertEqual(hw.n_devices, 8192)
        hw.validate()

    def test_compute_bound_ratio(self):
        self.assertGreater(ascend_910c().compute_bound_ratio, 5.0)

    def test_ridge_point(self):
        hw = ascend_910c()
        self.assertAlmostEqual(hw.ridge_point,
                               hw.matrix_tflops * 1e12 / (hw.mem_bandwidth_gbps * 1e9),
                               places=3)

    def test_times(self):
        hw = ascend_910c()
        self.assertGreater(hw.matrix_time(1e12), 0)
        self.assertGreater(hw.transfer_time(1e9), 0)

    def test_get_hardware(self):
        self.assertEqual(get_hardware("ascend-910c").name, "ascend-910c")
        self.assertEqual(get_hardware("NVIDIA-H100").name, "nvidia-h100")

    def test_unknown(self):
        with self.assertRaises(HardwareError):
            get_hardware("nope")

    def test_validate_rejects_bad(self):
        with self.assertRaises(HardwareError):
            HardwareProfile("bad", 0, 1, 1, 1).validate()


if __name__ == "__main__":
    unittest.main()
