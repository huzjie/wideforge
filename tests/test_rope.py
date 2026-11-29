import unittest
from wideforge.rope import apply_rope, rope_orthogonality, rope_angles


class TestRoPE(unittest.TestCase):
    def test_norm_preserved(self):
        self.assertAlmostEqual(rope_orthogonality(64), 1.0, places=4)

    def test_apply_length(self):
        x = [0.5] * 32
        y = apply_rope(x, 10)
        self.assertEqual(len(x), len(y))

    def test_angles(self):
        a = rope_angles(5, 64)
        self.assertEqual(len(a), 64)


if __name__ == "__main__":
    unittest.main()
