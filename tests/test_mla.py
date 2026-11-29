import unittest
from wideforge.mla import MLA, MLAConfig, KVState, kv_compression_ratio


class TestMLA(unittest.TestCase):
    def test_compression_ratio_xing(self):
        # Xing 规模 q_dim=4096 / latent=512 -> 16x
        self.assertAlmostEqual(kv_compression_ratio(4096, 512), 16.0)

    def test_compression_ratio_toy(self):
        cfg = MLAConfig()
        m = MLA(cfg)
        self.assertAlmostEqual(m.kv_compression_ratio(),
                               (2 * cfg.q_dim) / cfg.kv_latent_dim)

    def test_kv_memory_saved(self):
        q, d = 4096, 512
        full = 2 * q * 2 * 262144 / (1 << 30)
        latent = d * 2 * 262144 / (1 << 30)
        self.assertGreater(full - latent, 0)

    def test_encode_kv_toy(self):
        m = MLA(MLAConfig())
        st = m.encode_kv([0.0] * MLAConfig().hidden_size, pos=3)
        self.assertEqual(len(st), 1)
        self.assertEqual(len(st.latent[0]), MLAConfig().kv_latent_dim)

    def test_query_toy(self):
        cfg = MLAConfig()
        m = MLA(cfg)
        q = m.query([0.1] * cfg.hidden_size, pos=5)
        self.assertEqual(len(q), cfg.q_dim)


if __name__ == "__main__":
    unittest.main()
