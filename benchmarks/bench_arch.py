import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
"""wide-and-shallow 架构搜索基准。"""
from wideforge import xing41_preview, ascend_910c, nvidia_h100
from wideforge.arch_search import search_wide_shallow

for hw in (ascend_910c(), nvidia_h100()):
    rows = search_wide_shallow(xing41_preview(), hw)
    best, worst = rows[0], rows[-1]
    print(f"{hw.name}: 最优 {best.spec.name} vs 最差 {worst.spec.name} "
          f"增益 {best.throughput / worst.throughput - 1:.1%}")
