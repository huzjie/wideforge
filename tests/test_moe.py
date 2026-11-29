import unittest
from wideforge.moe import (MoEConfig, MoELayer, Router, sparsity_from_config)


class TestMoE(unittest.TestCase):
    def test_route_topk(self):
        cfg = MoEConfig()
        r = Router(cfg)
        out = r.route([0.1] * cfg.hidden_size)
        self.assertEqual(len(out.selected), cfg.top_k)
        self.assertAlmostEqual(sum(out.probs), 1.0, places=5)

    def test_aux_loss_positive(self):
        cfg = MoEConfig()
        r = Router(cfg)
        out = r.route([0.2] * cfg.hidden_size)
        self.assertGreaterEqual(out.aux_loss, 0.0)

    def test_forward_shape(self):
        cfg = MoEConfig()
        layer = MoELayer(cfg)
        out, r = layer.forward([0.0] * cfg.hidden_size)
        self.assertEqual(len(out), cfg.hidden_size)

    def test_sparsity(self):
        self.assertEqual(sparsity_from_config(16, 4), 4.0)

    def test_flops(self):
        cfg = MoEConfig()
        layer = MoELayer(cfg)
        self.assertGreater(layer.flops_per_token(), 0)


if __name__ == "__main__":
    unittest.main()
