"""索引共享（IndexShare）。

DSA 每层都要重建稀疏索引，建索引本身 O(seq·log seq)，在长上下文里不可忽略。
IndexShare 的关键取舍：**每 ``refresh`` 层重建一次，中间 ``refresh-1`` 层复用
上一层的索引**（Xing4.1-Preview 取 refresh=4，即中间 3 层复用）。

代价是「索引陈旧」——层间隐状态在变，旧索引可能漏掉本层真正重要的位置；
收益是「建索引开销摊薄 refresh 倍」。本模块给出确定性的调度器 + 陈旧度/收益
度量，供架构搜索在「新鲜 vs 省算力」之间权衡。
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class IndexShareConfig:
    refresh: int = 4  # 每隔多少层重建一次索引（=1 即每层都建，不共享）


@dataclass
class IndexShareDecision:
    refresh: bool
    reused_from: int  # -1 表示全新构建


class IndexShareScheduler:
    """按层判定「该重建还是复用」。"""

    def __init__(self, cfg: IndexShareConfig):
        if cfg.refresh < 1:
            raise ValueError("refresh 必须 >= 1")
        self.cfg = cfg

    def needs_refresh(self, layer: int) -> IndexShareDecision:
        """layer 从 0 开始。refresh=4 时第 0/4/8... 层重建，其余复用。"""
        r = self.cfg.refresh
        if layer % r == 0:
            return IndexShareDecision(True, -1)
        return IndexShareDecision(False, (layer // r) * r)

    def index_build_amortization(self) -> float:
        """建索引开销被摊薄的倍数（= refresh）。"""
        return float(self.cfg.refresh)

    def staleness(self, layer: int) -> int:
        """当前层复用索引的陈旧度（距离上次重建经过的层数，0=新鲜）。"""
        return layer % self.cfg.refresh


__all__ = ["IndexShareConfig", "IndexShareDecision", "IndexShareScheduler"]
