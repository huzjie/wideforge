"""架构协同设计搜索（wide-and-shallow）。

Xing4.1-Preview 最值钱的工程判断：**架构不是凭空设计，而是围绕硬件特征协同
设计**。团队比较过「60 层窄专家 vs 45 层宽专家」两套总参相当的方案，发现
加宽专家后矩阵乘法块更大、更契合昇腾的矩阵算力；减少的 15 层则降低归一化、
路由、调度等向量与串行开销——仅这一项调整，大规模训练吞吐提高约 10%。

本模块把这条判断量化成可复现的吞吐模型：

1. **矩阵项**：总 matmul FLOPs 恒定（总参恒定），但「实际能达到的矩阵算力」
   随专家块大小变化——宽专家 → 更大的 GEMM 输出维 → 矩阵单元利用率更高；
   窄专家 → 小矩阵块喂不饱矩阵单元（在「矩阵强、向量弱」的硬件上尤其吃亏）。
2. **向量/串行项**：归一化、softmax、路由、激活等向量运算与层间调度随
   **层数**线性增长——更少层 = 更少这类开销。
3. 两项相加：宽而浅在昇腾上胜出约 10%，在均衡硬件上差距缩小。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import List

from .arch import ArchSpec
from .hardware import HardwareProfile


@dataclass
class Candidate:
    spec: ArchSpec
    matmul_eff: float      # 矩阵算力利用率（相对基准专家块）
    throughput: float      # 训练吞吐（相对单位）


# 专家块对矩阵算力利用率的幂律指数（基准值）：越大表示「宽专家收益越明显」。
# 硬件「矩阵强/向量弱」越极端，该指数越高（昇腾 > 均衡硬件）。
_BLOCK_EXP_BASE = 0.10

# 每层「归一化 + 路由 + 调度」的向量/串行开销（flop 等价，量级示意）。
# 它随层数线性增长，由向量算力承担——因此在向量算力弱的昇腾上，
# 「减少层数」的收益比均衡硬件更明显。
_SERIAL_EQUIV = 1.1e7


def _block_exp(hw: HardwareProfile) -> float:
    """按硬件矩阵/向量比缩放 block 敏感度。"""
    return _BLOCK_EXP_BASE * (hw.compute_bound_ratio / 9.4)


def _matmul_eff(eh: int, ref_eh: int, hw: HardwareProfile) -> float:
    return (eh / ref_eh) ** _block_exp(hw)


def _active_moe_flops(spec: ArchSpec) -> float:
    """激活专家 + 共享专家的 FFN FLOPs（每 token，与总参成正相关）。"""
    n = spec.top_k + (1 if spec.shared_expert else 0)
    return spec.n_layers * n * 2.0 * spec.hidden_size * spec.expert_hidden


def evaluate_candidate(spec: ArchSpec, hw: HardwareProfile,
                       ref_eh: int = 3072) -> Candidate:
    eff = _matmul_eff(spec.expert_hidden, ref_eh, hw)
    achieved = hw.matrix_tflops * eff

    matmul_work = _active_moe_flops(spec)
    mat_time = matmul_work / (achieved * 1e12)

    # 向量/串行项：归一化 + 专家激活 + 路由/调度，随层数线性，向量算力承担
    vec_per_layer = 2.0 * spec.hidden_size + spec.expert_hidden + _SERIAL_EQUIV
    vec_time = (vec_per_layer * spec.n_layers) / (hw.vector_tflops * 1e12)

    total = mat_time + vec_time
    return Candidate(spec, eff, 1.0 / max(total, 1e-12))


def _solve_expert_hidden(base: ArchSpec, n_layers: int) -> int:
    """在「总参近似不变」约束下反解 expert_hidden（hidden 保持不变）。

    total ≈ n_layers * n_experts * 2 * hidden * eh  （MoE 主导项）
    """
    total = base.total_params()
    denom = n_layers * base.n_experts * 2 * base.hidden_size
    return max(256, int(round(total / denom)))


def search_wide_shallow(base: ArchSpec, hw: HardwareProfile,
                        layer_options=(60, 52, 45, 40, 36)) -> List[Candidate]:
    """枚举不同层数（专家宽度随之反解），总参近似不变。"""
    results: List[Candidate] = []
    for L in layer_options:
        eh = _solve_expert_hidden(base, L)
        cand = replace(
            base,
            name=f"cand-L{L}-eh{eh}",
            n_layers=L,
            expert_hidden=eh,
        )
        results.append(evaluate_candidate(cand, hw, base.expert_hidden))
    results.sort(key=lambda c: c.throughput, reverse=True)
    return results


__all__ = ["Candidate", "evaluate_candidate", "search_wide_shallow"]
