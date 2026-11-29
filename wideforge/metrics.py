"""指标与损失：负载均衡、专家利用率、稀疏比等可观测度量。"""
from __future__ import annotations

from typing import List


def expert_utilization(dispatch_counts: List[int]) -> float:
    """专家利用率：被命中专家占比。

    dispatch_counts[i] = 专家 i 在一批 token 中被选中的次数。
    利用率越低说明专家「闲的闲、忙的忙」，负载越不均衡。
    """
    if not dispatch_counts:
        return 0.0
    return sum(1 for c in dispatch_counts if c > 0) / len(dispatch_counts)


def load_balance_ratio(dispatch_counts: List[int]) -> float:
    """负载均衡比 = min / max 命中次数（1.0 表示完全均衡）。"""
    if not dispatch_counts or max(dispatch_counts) == 0:
        return 0.0
    return min(dispatch_counts) / max(dispatch_counts)


def coefficient_of_variation(dispatch_counts: List[int]) -> float:
    """命中次数的变异系数（CV），越小越均衡。"""
    if not dispatch_counts:
        return 0.0
    n = len(dispatch_counts)
    mean = sum(dispatch_counts) / n
    if mean == 0:
        return 0.0
    var = sum((c - mean) ** 2 for c in dispatch_counts) / n
    return (var ** 0.5) / mean


__all__ = ["expert_utilization", "load_balance_ratio", "coefficient_of_variation"]
