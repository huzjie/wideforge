import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
"""最小示例：3 行看到核心数字。"""
from wideforge import xing41_preview, ascend_910c, prefill_speedup, kv_compression_ratio

spec, hw = xing41_preview(), ascend_910c()
print(f"总参 {spec.total_params()/1e9:.0f}B / 激活 {spec.active_params()/1e9:.1f}B / 稀疏 {spec.sparsity():.1f}x")
print(f"MLA KV 压缩 {kv_compression_ratio(4096, 512):.0f}x")
print(f"256K Prefill 加速 {prefill_speedup(spec, hw, 262144):.2f}x")
