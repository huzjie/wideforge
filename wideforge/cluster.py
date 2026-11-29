"""集群并行切分（HyperParallel）。

8192 张昇腾 910C 训 285B 模型，单卡装不下、单卡也算不动，必须把并行切分
组合起来。四种并行各管一段：

- DP（数据并行）：切 batch，多卡各算一份，梯度 AllReduce；
- TP（张量并行）：把单层矩阵按列/行切到多卡，卡间高频通信；
- PP（流水线并行）：按层切段，卡间只传激活，通信低频但有空泡；
- EP（专家并行）：MoE 把专家分布到不同卡，路由跨卡通信。

本模块负责给定「设备数 + 架构」给出一种**合法且均衡**的切分方案，并估算
通信量。切分约束：dp * tp * pp * ep == n_devices。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from .errors import ClusterError


@dataclass
class ParallelPlan:
    dp: int
    tp: int
    pp: int
    ep: int
    n_devices: int

    @property
    def valid(self) -> bool:
        return self.dp * self.tp * self.pp * self.ep == self.n_devices

    def to_dict(self) -> Dict[str, int]:
        return {"dp": self.dp, "tp": self.tp, "pp": self.pp, "ep": self.ep}


def _factor(n: int) -> list:
    """n 的所有因子（降序）。"""
    out = [i for i in range(1, int(n ** 0.5) + 1) if n % i == 0]
    large = [n // i for i in out if i != n // i]
    return sorted(out + large, reverse=True)


def plan_parallelism(n_devices: int, n_layers: int, n_experts: int) -> ParallelPlan:
    """给出一套均衡切分。

    启发式：PP 不超过层数、TP 尽量小（通信贵）、EP 优先分专家、DP 吃剩下的。
    """
    if n_devices < 1:
        raise ClusterError("设备数必须 >= 1")
    if n_layers < 1:
        raise ClusterError("层数必须 >= 1")

    best: ParallelPlan | None = None
    best_score = -1.0

    for pp in _factor(n_devices):
        if pp > n_layers:
            continue
        rest = n_devices // pp
        for ep in _factor(rest):
            if ep > n_experts * 2:  # EP 上限：专家数（允许跨卡分专家）
                continue
            rest2 = rest // ep
            for tp in _factor(rest2):
                dp = rest2 // tp
                plan = ParallelPlan(dp, tp, pp, ep, n_devices)
                # 评分：偏好「DP 大（省通信）、TP 小（通信贵）、PP 适中」
                score = dp * 100 - tp * 10 - pp * 5 + ep * 2
                if score > best_score:
                    best_score = score
                    best = plan
    if best is None:
        best = ParallelPlan(n_devices, 1, 1, 1, n_devices)
    return best


def estimate_comm_bytes(plan: ParallelPlan, hidden_size: int,
                        seq: int, bytes_per_param: int = 2) -> Dict[str, float]:
    """估算各并行维度的通信量（GB/步，量级示意）。

    - DP：每步 AllReduce 一份完整梯度 ≈ 总参字节（按 DP 维度平均后可忽略）；
    - TP：每层每 token 多次 AllReduce 激活；
    - PP：只传层间激活；
    - EP：路由后 token 分发到专家卡。
    """
    comm = {}
    # DP 梯度 AllReduce（每卡持有的参数份）
    comm["dp"] = hidden_size * hidden_size * bytes_per_param / plan.dp
    # TP 激活 AllReduce（高频）
    comm["tp"] = hidden_size * seq * bytes_per_param * 2
    # PP 激活传递
    comm["pp"] = hidden_size * seq * bytes_per_param * plan.pp
    # EP token 分发
    comm["ep"] = hidden_size * seq * bytes_per_param * (plan.ep - 1) / max(plan.ep, 1)
    return {k: v / (1 << 30) for k, v in comm.items()}


__all__ = ["ParallelPlan", "plan_parallelism", "estimate_comm_bytes"]
