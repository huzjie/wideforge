import unittest
from wideforge.arch import ArchSpec, xing41_preview, xing41_deep_narrow
from wideforge.errors import ArchitectureError


class TestArch(unittest.TestCase):
    def setUp(self):
        self.spec = xing41_preview()

    def test_total_params_order(self):
        # 285B 量级（示意，允许 ±15%）
        self.assertGreater(self.spec.total_params(), 2.5e11)
        self.assertLess(self.spec.total_params(), 3.3e11)

    def test_active_params_order(self):
        # 17B 量级
        self.assertGreater(self.spec.active_params(), 1.3e10)
        self.assertLess(self.spec.active_params(), 2.1e10)

    def test_sparsity(self):
        self.assertGreater(self.spec.sparsity(), 15.0)
        self.assertLess(self.spec.sparsity(), 20.0)

    def test_active_le_total(self):
        self.assertLess(self.spec.active_params(), self.spec.total_params())

    def test_ffn_flops(self):
        self.assertGreater(self.spec.ffn_flops_per_token(), 0)
        self.assertGreater(self.spec.attn_flops_per_token(1024), 0)

    def test_deep_narrow_has_similar_params(self):
        deep = xing41_deep_narrow()
        ratio = deep.total_params() / self.spec.total_params()
        self.assertGreater(ratio, 0.5)
        self.assertLess(ratio, 2.0)

    def test_validate_rejects_bad(self):
        with self.assertRaises(ArchitectureError):
            ArchSpec("x", n_experts=4, top_k=8).validate()


if __name__ == "__main__":
    unittest.main()
