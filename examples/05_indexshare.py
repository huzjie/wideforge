import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""IndexShare 索引复用调度。"""
from wideforge import IndexShareScheduler, IndexShareConfig

iss = IndexShareScheduler(IndexShareConfig(refresh=4))
print("IndexShare 调度（refresh=4）:")
for L in range(10):
    d = iss.needs_refresh(L)
    tag = "重建" if d.refresh else f"复用 L{d.reused_from}"
    print(f"  L{L}: {tag} (陈旧度 {iss.staleness(L)})")
print(f"建索引开销摊薄 {iss.index_build_amortization():.0f}x")
