"""端到端冒烟：一次 import 跑通所有公开 API。"""
import unittest
import wideforge


class TestIntegration(unittest.TestCase):
    def test_imports(self):
        spec = wideforge.xing41_preview()
        hw = wideforge.ascend_910c()
        self.assertGreater(spec.total_params(), 1e11)
        self.assertGreater(hw.matrix_tflops, 0)
        self.assertGreater(wideforge.kv_compression_ratio(4096, 512), 10)
        self.assertTrue(wideforge.run_bench(spec, hw).all_passed)

    def test_version(self):
        self.assertIsInstance(wideforge.__version__, str)


if __name__ == "__main__":
    unittest.main()
