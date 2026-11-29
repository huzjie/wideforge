import unittest
from wideforge.trainer import estimate_training
from wideforge.arch import xing41_preview
from wideforge.hardware import ascend_910c


class TestTrainer(unittest.TestCase):
    def test_estimate(self):
        est = estimate_training(xing41_preview(), ascend_910c(),
                                tokens_per_step=8 * 4096)
        self.assertGreater(est.throughput, 0)
        self.assertGreater(est.mfu, 0.0)
        self.assertLess(est.mfu, 1.0)
        self.assertGreaterEqual(est.bubble_ratio, 0.0)
        self.assertLess(est.bubble_ratio, 1.0)


if __name__ == "__main__":
    unittest.main()
