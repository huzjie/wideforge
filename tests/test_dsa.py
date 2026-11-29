import unittest
from wideforge.dsa import (DSA, DSAConfig, SparseIndex,
                           dense_flops_per_token, index_build_flops)


class TestDSA(unittest.TestCase):
    def test_attended_monotone_bounded(self):
        dsa = DSA(DSAConfig())
        prev = 0
        for seq in (128, 1024, 4096, 16384, 65536, 262144):
            c = dsa.attended_count(seq)
            self.assertLessEqual(c, seq)
            self.assertGreaterEqual(c, prev)
            prev = c

    def test_sparse_much_less_than_dense(self):
        dsa = DSA(DSAConfig())
        self.assertLess(dsa.attended_count(262144), 262144 // 4)

    def test_build_index(self):
        dsa = DSA(DSAConfig())
        scores = [float(i % 17) for i in range(4096)]
        idx = dsa.build_index(4096, scores, layer=0)
        self.assertIsInstance(idx, SparseIndex)
        self.assertGreater(idx.num_selected, 0)
        self.assertIn(0, idx)  # 句首总在

    def test_index_reuse(self):
        dsa = DSA(DSAConfig())
        scores = [float(i % 13) for i in range(4096)]
        idx0 = dsa.build_index(4096, scores, layer=0)
        idx1 = dsa.build_index(4096, scores, layer=1, prev_index=idx0)
        self.assertEqual(idx0.positions, idx1.positions)

    def test_flops(self):
        self.assertGreater(dense_flops_per_token(4096, 128), 0)
        self.assertGreater(index_build_flops(4096), 0)


if __name__ == "__main__":
    unittest.main()
