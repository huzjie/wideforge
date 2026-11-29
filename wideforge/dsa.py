"""深度稀疏注意力（DeepSeek Sparse Attention, DSA）。

长上下文里，逐 token 全量注意力是 O(seq²) 的显存/算力黑洞。DSA 把「看全部」
降级成「看关键的」：每个查询只关注三类位置——
① 前 ``first_tokens`` 个（句首全局信息）
② 滑动窗口 ``window_size`` 个（局部上下文）
③ 压缩分支 ``seq // compression`` 个（粗粒度全局）
④ 稀疏检索 ``top_r`` 个高相关位置（细粒度全局）

稀疏索引本身很贵，所以配合 IndexShare（见 indexshare.py）按层复用。
本模块给出一套确定性的「稀疏位置选择」+「稀疏注意力」实现与 FLOPs 度量。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from .utils import topk, log2


@dataclass
class SparseIndex:
    """某层的稀疏位置索引。"""
    positions: List[int] = field(default_factory=list)
    layer: int = 0
    seq_len: int = 0

    @property
    def num_selected(self) -> int:
        return len(self.positions)

    def __contains__(self, pos: int) -> bool:
        return pos in self.positions


@dataclass
class DSAConfig:
    first_tokens: int = 64
    window_size: int = 1024
    top_r: int = 2048
    compression: int = 24


class DSA:
    """确定性稀疏注意力。"""

    def __init__(self, cfg: DSAConfig):
        self.cfg = cfg

    def attended_count(self, seq: int) -> int:
        """给定序列长度，每个查询实际关注的 token 数（上界为 seq）。"""
        if seq <= 0:
            return 0
        compressed = seq // self.cfg.compression
        count = (self.cfg.first_tokens + self.cfg.window_size
                 + self.cfg.top_r + compressed)
        return min(seq, count)

    def build_index(self, seq: int, key_scores: List[float], layer: int,
                    prev_index: "SparseIndex | None" = None) -> SparseIndex:
        """构建稀疏索引。

        key_scores 是每个历史位置的「相关性打分」（真实部署用 q·k 或专用打分
        头；这里由上游传入，保持确定性）。若传入 prev_index 且维度一致，
        可复用其 positions（IndexShare 场景）。
        """
        if seq <= 0:
            return SparseIndex([], layer, 0)
        # 压缩分支：等距采样 seq//compression 个位置（粗粒度全局）
        compressed = seq // self.cfg.compression
        comp_pos = [i * self.cfg.compression for i in range(compressed)]
        # 滑动窗口：末尾 window_size 个
        win_pos = list(range(max(0, seq - self.cfg.window_size), seq))
        # 句首
        first_pos = list(range(min(self.cfg.first_tokens, seq)))
        # 稀疏检索：top_r 个高分位置（排除已选，简化起见允许重叠后去重）
        if prev_index is not None and prev_index.seq_len == seq:
            top_pos = prev_index.positions
        else:
            k = min(self.cfg.top_r, seq)
            top_pos = topk(key_scores, k)
        merged = sorted(set(first_pos + win_pos + comp_pos + top_pos))
        return SparseIndex(merged, layer, seq)

    def flops_per_token(self, seq: int) -> float:
        """每个查询 token 的注意力 FLOPs（约 2 * attended * head_dim）。"""
        return 2.0 * self.attended_count(seq)


def dense_flops_per_token(seq: int, head_dim: int) -> float:
    """全量注意力每查询 token FLOPs。"""
    return 2.0 * seq * head_dim


def index_build_flops(seq: int) -> float:
    """建稀疏索引的开销（打分 + 排序 ≈ seq * log2(seq)）。"""
    return seq * log2(seq + 1)


__all__ = ["SparseIndex", "DSAConfig", "DSA",
           "dense_flops_per_token", "index_build_flops"]
