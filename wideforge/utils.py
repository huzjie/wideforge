"""通用工具函数：纯 Python、零第三方依赖。"""
from __future__ import annotations

import math
from typing import Any, Iterable, List


def clamp(x: float, lo: float, hi: float) -> float:
    """把 x 限制在 [lo, hi]。"""
    return max(lo, min(hi, x))


def prod(iterable: Iterable[float]) -> float:
    """累乘。"""
    r = 1.0
    for x in iterable:
        r *= x
    return r


def softmax(logits: List[float]) -> List[float]:
    """数值稳定的 softmax。"""
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def topk(values: List[float], k: int) -> List[int]:
    """返回前 k 大的下标（按值降序，稳定）。"""
    idx = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
    return idx[:k]


def argmax(values: List[float]) -> int:
    return max(range(len(values)), key=lambda i: values[i])


def silu(x: float) -> float:
    """SiLU（Swish）激活。"""
    return x / (1.0 + math.exp(-x))


def log2(x: float) -> float:
    """log2，处理 x<=0 返回 0。"""
    return math.log2(x) if x > 1 else 0.0


def fmt(x: float, unit: str = "") -> str:
    """人性化数字。"""
    for scale, name in [(1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")]:
        if abs(x) >= scale:
            return f"{x / scale:.2f}{name}{unit}"
    return f"{x:.2f}{unit}"


def human_bytes(b: float) -> str:
    for scale, name in [(1 << 30, "GiB"), (1 << 20, "MiB"), (1 << 10, "KiB")]:
        if b >= scale:
            return f"{b / scale:.2f} {name}"
    return f"{b:.1f} B"


def ensure_list(x: Any) -> List[Any]:
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


__all__ = [
    "clamp",
    "prod",
    "softmax",
    "topk",
    "argmax",
    "silu",
    "log2",
    "fmt",
    "human_bytes",
    "ensure_list",
]
