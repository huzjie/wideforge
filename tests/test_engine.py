import unittest
from wideforge.engine import (prefill_breakdown, prefill_throughput,
                              prefill_speedup, prefill_sweep, MODE_BASELINE,
                              MODE_PROPOSED)
from wideforge.arch import xing41_preview
from wideforge.hardware import ascend_910c


class TestEngine(unittest.TestCase):
    def setUp(self):
        self.spec = xing41_preview()
        self.hw = ascend_910c()

    def test_breakdown_fields(self):
        b = prefill_breakdown(self.spec, self.hw, 4096, MODE_PROPOSED)
        self.assertGreater(b.attn, 0)
        self.assertGreater(b.ffn, 0)
        self.assertGreater(b.total, 0)

    def test_speedup_monotone(self):
        speeds = [prefill_speedup(self.spec, self.hw, s)
                  for s in (1024, 4096, 16384, 65536, 262144, 1048576)]
        for i in range(len(speeds) - 1):
            self.assertGreaterEqual(speeds[i + 1], speeds[i] - 1e-9)

    def test_speedup_256k_band(self):
        sp = prefill_speedup(self.spec, self.hw, 262144)
        self.assertGreaterEqual(sp, 3.8)
        self.assertLessEqual(sp, 5.2)

    def test_speedup_1m_grows(self):
        self.assertGreater(prefill_speedup(self.spec, self.hw, 1048576),
                           prefill_speedup(self.spec, self.hw, 262144))

    def test_sweep_len(self):
        rows = prefill_sweep(self.spec, self.hw)
        self.assertEqual(len(rows), 6)
        self.assertEqual(len(rows[0]), 4)

    def test_throughput_positive(self):
        self.assertGreater(prefill_throughput(self.spec, self.hw, 4096), 0)


if __name__ == "__main__":
    unittest.main()
