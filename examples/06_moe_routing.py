import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""MoE 路由与稀疏激活。"""
from wideforge import MoEConfig, MoELayer
from wideforge.moe import sparsity_from_config
from wideforge import xing41_preview

cfg = MoEConfig()
layer = MoELayer(cfg)
out, r = layer.forward([0.3] * cfg.hidden_size)
print(f"玩具级 MoE: {cfg.n_experts} 专家 / top_k={cfg.top_k}")
print(f"  top1 专家={r.top1}, 选中 {len(r.selected)} 个, aux_loss={r.aux_loss:.4f}")
spec = xing41_preview()
print(f"Xing 规模: 专家稀疏比={sparsity_from_config(spec.n_experts, spec.top_k):.1f}x, 整模型={spec.sparsity():.1f}x")
