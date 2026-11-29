import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""长上下文 Prefill 加速比。"""
from wideforge import xing41_preview, ascend_910c, prefill_sweep

spec, hw = xing41_preview(), ascend_910c()
print("Prefill 吞吐（baseline=纯MLA密集 vs proposed=MoE+MLA+DSA+IndexShare）:")
print(f"  {'seq':>8} {'加速比':>8}")
for seq, _, _, sp in prefill_sweep(spec, hw):
    print(f"  {seq:>8} {sp:>8.2f}x")
