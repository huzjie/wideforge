import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""wide-and-shallow 架构搜索。"""
from wideforge import xing41_preview, ascend_910c, nvidia_h100
from wideforge.arch_search import search_wide_shallow

for hw in (ascend_910c(), nvidia_h100()):
    print(f"硬件={hw.name}（总参≈293B 不变，反解专家宽度）:")
    print(f"  {'候选':<18} {'层数':>4} {'专家宽':>6} {'吞吐(rel)':>10}")
    for c in search_wide_shallow(xing41_preview(), hw):
        print(f"  {c.spec.name:<18} {c.spec.n_layers:>4} {c.spec.expert_hidden:>6} {c.throughput:>10.0f}")
