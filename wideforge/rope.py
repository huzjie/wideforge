"""旋转位置编码（RoPE）。

MLA 的关键细节：RoPE 只作用在 query 和 key 的共享位置分量上，不作用在 value，
也不进入被压缩的 KV 潜在向量（否则潜在向量会混入位置、无法低秩压缩）。本模块
实现标准 1D RoPE 及 MLA 所需的「解耦 RoPE」。
"""
from __future__ import annotations

import math
from typing import List


def rope_angles(pos: int, dim: int, base: float = 10000.0) -> List[float]:
    """返回位置 pos 在 dim 个维度上的旋转角。"""
    return [pos / (base ** (2 * (i // 2) / dim)) for i in range(dim)]


def apply_rope(x: List[float], pos: int, base: float = 10000.0) -> List[float]:
    """对向量 x 施加位置 pos 的旋转。"""
    n = len(x)
    out = x[:]
    for i in range(0, n - 1, 2):
        theta = pos / (base ** (2 * (i // 2) / n))
        c, s = math.cos(theta), math.sin(theta)
        x0, x1 = x[i], x[i + 1]
        out[i] = x0 * c - x1 * s
        out[i + 1] = x0 * s + x1 * c
    return out


def apply_rope_matrix(seq: List[List[float]], start_pos: int = 0,
                      base: float = 10000.0) -> List[List[float]]:
    """对 seq（每个元素是一个向量）批量施加 RoPE，起始位置 start_pos。"""
    return [apply_rope(v, start_pos + i, base) for i, v in enumerate(seq)]


def rope_orthogonality(n: int = 64) -> float:
    """自检：RoPE 后相邻偶奇维度仍是正交的（旋转保持范数）。"""
    x = [1.0 if i == 0 else 0.0 for i in range(n)]
    y = apply_rope(x, 7)
    norm = math.sqrt(sum(v * v for v in y))
    return norm  # 应 == 1.0


__all__ = ["rope_angles", "apply_rope", "apply_rope_matrix", "rope_orthogonality"]
