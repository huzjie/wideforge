import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
"""Prefill 吞吐基准脚本（可独立运行）。"""
from wideforge import xing41_preview, ascend_910c, prefill_sweep, prefill_breakdown

spec, hw = xing41_preview(), ascend_910c()
print("seq, baseline_tps, proposed_tps, speedup")
for seq, bt, pt, sp in prefill_sweep(spec, hw):
    print(f"{seq}, {bt:.0f}, {pt:.0f}, {sp:.2f}")

print()
b = prefill_breakdown(spec, hw, 262144, "proposed")
print(f"256K 每 token flop 等价分解: 权重{b.weight_amortized:.1e} 注意力{b.attn:.1e} "
      f"FFN{b.ffn:.1e} 索引{b.index:.1e} KV{b.kv:.1e}")
