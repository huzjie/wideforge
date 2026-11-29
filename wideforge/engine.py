"""推理引擎与 Roofline 吞吐预估。

把一次 Prefill 的耗时拆成「算力项 + 显存项」，用 Roofline 拐点把字节换算成
等价 FLOPs，从而在不跑真实集群的前提下，客观回答「DSA/MLA/IndexShare 到底
省在哪、能省多少」。

模型（每 token 每层，flop 等价）：
- 权重加载（摊薄到 token）：ridge * 总参字节 / seq
- 注意力：2 * attended * q_dim（dense 时 attended=seq）
- MoE FFN：2 * hidden * expert_hidden * (top_k + shared)
- 建稀疏索引：seq * log2(seq) / refresh（仅 proposed，IndexShare 摊薄）
- KV 搬运：ridge * 潜在 KV 字节（MLA，两种模式相同）

关键结论（与 Xing4.1-Preview 论文同向）：DSA 的加速在**长上下文**才显著——
短上下文时权重加载占主导，两种模式差别不大；上下文拉长后注意力成为瓶颈，
稀疏注意力的收益才释放出来。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

from .arch import ArchSpec
from .hardware import HardwareProfile
from .dsa import dense_flops_per_token, index_build_flops
from .utils import log2


MODE_BASELINE = "baseline"   # 纯 MLA + 密集注意力
MODE_PROPOSED = "proposed"   # MoE + MLA + DSA + IndexShare


@dataclass
class PrefillBreakdown:
    mode: str
    seq: int
    weight_amortized: float   # 权重加载（摊薄，flop 等价/每 token）
    attn: float               # 注意力 FLOPs / 每 token
    ffn: float                # MoE FFN FLOPs / 每 token
    index: float              # 建索引 FLOPs / 每 token
    kv: float                 # KV 搬运（flop 等价 / 每 token）
    total: float              # 每 token 总 flop 等价

    @property
    def flops_per_token(self) -> float:
        return self.total


def _sparse_attended(spec: ArchSpec, seq: int) -> int:
    """DSA 每个查询实际关注的 token 数。"""
    comp = seq // spec.dsa_compression
    return min(seq, spec.dsa_first_tokens + spec.dsa_window_size
               + spec.dsa_top_r + comp)


def prefill_breakdown(spec: ArchSpec, hw: HardwareProfile, seq: int,
                      mode: str = MODE_PROPOSED) -> PrefillBreakdown:
    ridge = hw.ridge_point
    weight_bytes = spec.total_params() * hw.bytes_per_param
    weight_amortized = ridge * weight_bytes / max(seq, 1)

    if mode == MODE_BASELINE:
        attn = dense_flops_per_token(seq, spec.q_dim)
        index = 0.0
    else:
        attended = _sparse_attended(spec, seq)
        attn = spec.attn_flops_per_token(attended)
        index = index_build_flops(seq) / spec.indexshare_refresh

    ffn = spec.ffn_flops_per_token()
    kv = ridge * spec.kv_latent_dim * hw.bytes_per_param  # MLA 潜在 KV

    total = weight_amortized + attn + ffn + index + kv
    return PrefillBreakdown(mode, seq, weight_amortized, attn, ffn, index, kv,
                            total)


def prefill_throughput(spec: ArchSpec, hw: HardwareProfile, seq: int,
                       mode: str = MODE_PROPOSED) -> float:
    """Prefill 吞吐（token/s）= 矩阵算力 / 每 token flop 等价。"""
    b = prefill_breakdown(spec, hw, seq, mode)
    return (hw.matrix_tflops * 1e12) / max(b.total, 1e-9)


def prefill_speedup(spec: ArchSpec, hw: HardwareProfile, seq: int) -> float:
    """proposed 相对 baseline 的 Prefill 加速比。"""
    base = prefill_breakdown(spec, hw, seq, MODE_BASELINE)
    prop = prefill_breakdown(spec, hw, seq, MODE_PROPOSED)
    return base.total / max(prop.total, 1e-9)


def prefill_sweep(spec: ArchSpec, hw: HardwareProfile,
                  seqs=(1024, 4096, 16384, 65536, 262144, 1048576)) -> list:
    """返回 [(seq, baseline_吞吐, proposed_吞吐, 加速比), ...]。"""
    out = []
    for s in seqs:
        bt = prefill_throughput(spec, hw, s, MODE_BASELINE)
        pt = prefill_throughput(spec, hw, s, MODE_PROPOSED)
        out.append((s, bt, pt, prefill_speedup(spec, hw, s)))
    return out


__all__ = [
    "MODE_BASELINE",
    "MODE_PROPOSED",
    "PrefillBreakdown",
    "prefill_breakdown",
    "prefill_throughput",
    "prefill_speedup",
    "prefill_sweep",
]
