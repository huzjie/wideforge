"""训练吞吐预估（8192 卡集群）。

把「算力项 + 通信项 + 流水线空泡」合并，估算一个训练 step 的耗时与 MFU
（模型算力利用率）。用于验证「wide-and-shallow 在昇腾上训练吞吐约 +10%」
这类架构判断，以及不同并行切分的通信开销。

MFU = 实际 FLOPs/s / 理论峰值 FLOPs/s，是集群训练效率的黄金指标。
"""
from __future__ import annotations

from dataclasses import dataclass

from .arch import ArchSpec
from .hardware import HardwareProfile
from .cluster import plan_parallelism, estimate_comm_bytes


@dataclass
class TrainingEstimate:
    tokens_per_step: int
    total_flops: float          # 一步总 FLOPs
    compute_time: float         # 纯算力耗时（秒）
    comm_time: float            # 通信耗时（秒）
    bubble_ratio: float         # 流水线空泡占比
    step_time: float            # 总步耗时（秒）
    throughput: float           # token/s
    mfu: float                  # 模型算力利用率


def _fwd_bwd_flops(spec: ArchSpec, tokens: int) -> float:
    """前向+反向约 3 倍前向 FLOPs（激活参数口径）。"""
    per_token = spec.ffn_flops_per_token() + spec.attn_flops_per_token(
        spec.dsa_window_size + spec.dsa_top_r)
    return 3.0 * per_token * tokens


def estimate_training(spec: ArchSpec, hw: HardwareProfile, tokens_per_step: int,
                      dp: int | None = None, pp: int | None = None,
                      ep: int | None = None, tp: int | None = None) -> TrainingEstimate:
    plan = plan_parallelism(hw.n_devices, spec.n_layers, spec.n_experts)
    if dp is not None:
        plan.dp = dp
    if pp is not None:
        plan.pp = pp
    if ep is not None:
        plan.ep = ep
    if tp is not None:
        plan.tp = tp

    # 每张卡平均承担的 token 数
    tokens_per_device = tokens_per_step / max(plan.dp, 1)
    total_flops = _fwd_bwd_flops(spec, tokens_per_device)
    compute_time = total_flops / (hw.matrix_tflops * 1e12)

    # 通信：全归约 + 专家分发，用 interconnect 带宽
    comm = estimate_comm_bytes(plan, spec.hidden_size, spec.max_seq_len // 100)
    comm_bytes = sum(comm.values()) * (1 << 30)
    comm_time = comm_bytes / (hw.interconnect_gbps * 1e9)

    # 流水线空泡（PP 越大空泡越大）
    bubble_ratio = (plan.pp - 1) / (plan.pp + 8) if plan.pp > 1 else 0.0

    step_time = compute_time + comm_time
    step_time *= (1.0 + bubble_ratio)
    throughput = tokens_per_step / max(step_time, 1e-9)

    peak = hw.matrix_tflops * 1e12 * hw.n_devices
    mfu = (total_flops * plan.dp / max(step_time, 1e-9)) / peak

    return TrainingEstimate(tokens_per_step, total_flops, compute_time,
                            comm_time, bubble_ratio, step_time, throughput, mfu)


__all__ = ["TrainingEstimate", "estimate_training", "_fwd_bwd_flops"]
