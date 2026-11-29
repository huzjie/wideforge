import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""架构与参数概览。"""
from wideforge import xing41_preview
from wideforge.utils import fmt

spec = xing41_preview()
print(f"架构: {spec.name}")
print(f"  层数={spec.n_layers} 隐层={spec.hidden_size} 专家={spec.n_experts} top_k={spec.top_k}")
print(f"  总参={fmt(spec.total_params())} 激活参={fmt(spec.active_params())} 稀疏={spec.sparsity():.1f}x")
print(f"  MLA KV 潜在维={spec.kv_latent_dim} DSA 压缩={spec.dsa_compression} IndexShare={spec.indexshare_refresh}")
