import unittest
from wideforge.bench import run_bench
from wideforge.arch import xing41_preview
from wideforge.hardware import ascend_910c


class TestBench(unittest.TestCase):
    def test_bench_all_passed(self):
        rep = run_bench(xing41_preview(), ascend_910c())
        self.assertTrue(rep.all_passed)
        self.assertEqual(len(rep.rows), 6)
        self.assertGreater(rep.kv_ratio, 10)
        self.assertGreater(rep.moe_sparsity, 10)


if __name__ == "__main__":
    unittest.main()
