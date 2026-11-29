import unittest
from wideforge.utils import (clamp, softmax, topk, argmax, silu, fmt, prod)


class TestUtils(unittest.TestCase):
    def test_clamp(self):
        self.assertEqual(clamp(5, 0, 3), 3)
        self.assertEqual(clamp(-1, 0, 3), 0)

    def test_softmax(self):
        p = softmax([1.0, 2.0, 3.0])
        self.assertAlmostEqual(sum(p), 1.0, places=6)
        self.assertEqual(argmax(p), 2)

    def test_topk(self):
        self.assertEqual(topk([1, 5, 3, 9], 2), [3, 1])

    def test_silu(self):
        self.assertAlmostEqual(silu(0.0), 0.0)

    def test_fmt(self):
        self.assertEqual(fmt(2.5e9), "2.50B")
        self.assertIn("M", fmt(3.0e6))

    def test_prod(self):
        self.assertEqual(prod([2, 3, 4]), 24)


if __name__ == "__main__":
    unittest.main()
