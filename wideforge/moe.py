"""混合专家（Mixture-of-Experts, MoE）。

千亿参数 ≠ 每 token 全量计算。MoE 用「路由 + 稀疏激活」：总参数很大（285B），
但单个 token 只激活 top_k 个专家 + 共享专家（激活约 17B）。路由负责选专家，
负载均衡损失负责让专家「雨露均沾」、避免少数专家被打爆。

Xing4.1-Preview：256 专家、top_k 激活、+共享专家，稀疏比 ≈ 17×（量级示意）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .utils import softmax, topk, silu, argmax
from .errors import ShapeError


@dataclass
class MoEConfig:
    # 注意：这是「玩具级」配置，用于演示路由/稀疏激活/负载均衡的**机制**。
    # 真实 285B 规模由 ArchSpec 建模（参数/FLOPs 纯算术，不物化权重）。
    hidden_size: int = 64
    n_experts: int = 16
    top_k: int = 4
    expert_hidden: int = 64
    shared_expert: bool = True
    router_bias: bool = False


@dataclass
class RouterOutput:
    logits: List[float]           # 每个专家的门控 logits
    probs: List[float]            # softmax 概率
    selected: List[int]           # 选中的 top_k 专家下标
    aux_loss: float               # 负载均衡辅助损失

    @property
    def top1(self) -> int:
        return argmax(self.probs)


class Router:
    """稀疏路由：门控打分 -> top-k 选择 -> 负载均衡损失。"""

    def __init__(self, cfg: MoEConfig, seed: int = 0):
        self.cfg = cfg
        import random
        rng = random.Random(seed)
        self.w_gate = [[rng.uniform(-1, 1) / (cfg.hidden_size ** 0.5)
                        for _ in range(cfg.hidden_size)]
                       for _ in range(cfg.n_experts)]

    def _logits(self, x: List[float]) -> List[float]:
        return [sum(wij * xj for wij, xj in zip(row, x)) for row in self.w_gate]

    def route(self, x: List[float]) -> RouterOutput:
        logits = self._logits(x)
        probs = softmax(logits)
        selected = topk(logits, self.cfg.top_k)
        aux = self.load_balance_loss(probs)
        return RouterOutput(logits, probs, selected, aux)

    def load_balance_loss(self, probs: List[float]) -> float:
        """负载均衡辅助损失（均值平方惩罚）。

        L_aux = n_experts * mean(f_i * p_i)，f_i 为专家 i 被选中的频率。
        当所有专家被均匀选中、概率均匀时最小。
        """
        n = self.cfg.n_experts
        f_i = 1.0 / n  # 单 token 视角下的「理想均匀频率」近似
        return n * sum(f_i * p for p in probs)


@dataclass
class ExpertFFN:
    """单专家前馈网络：W1(h->eh) -> SiLU -> W2(eh->h)。"""
    cfg: MoEConfig
    seed: int = 0

    def __post_init__(self):
        import random
        rng = random.Random(self.seed)
        h, eh = self.cfg.hidden_size, self.cfg.expert_hidden
        self.w1 = [[rng.uniform(-1, 1) / (h ** 0.5) for _ in range(h)]
                   for _ in range(eh)]
        self.w2 = [[rng.uniform(-1, 1) / (eh ** 0.5) for _ in range(eh)]
                   for _ in range(h)]

    def forward(self, x: List[float]) -> List[float]:
        mid = [silu(sum(wij * xj for wij, xj in zip(row, x))) for row in self.w1]
        return [sum(wij * mj for wij, mj in zip(row, mid)) for row in self.w2]


class MoELayer:
    """完整 MoE 层：路由 -> 稀疏分发 -> 专家计算 -> 加权合并。"""

    def __init__(self, cfg: MoEConfig, seed: int = 0):
        self.cfg = cfg
        self.router = Router(cfg, seed)
        self.experts = [ExpertFFN(cfg, seed + 100 + i)
                        for i in range(cfg.n_experts)]
        self.shared = ExpertFFN(cfg, seed + 999) if cfg.shared_expert else None

    def forward(self, x: List[float]) -> tuple:
        """返回 (输出, 路由输出)。"""
        r = self.router.route(x)
        out = [0.0] * self.cfg.hidden_size
        for i in r.selected:
            w = r.probs[i]
            yi = self.experts[i].forward(x)
            for j in range(self.cfg.hidden_size):
                out[j] += w * yi[j]
        if self.shared is not None:
            ys = self.shared.forward(x)
            for j in range(self.cfg.hidden_size):
                out[j] += ys[j]
        return out, r

    def flops_per_token(self) -> float:
        n = self.cfg.top_k + (1 if self.cfg.shared_expert else 0)
        return n * 2.0 * self.cfg.hidden_size * self.cfg.expert_hidden


def sparsity_from_config(n_experts: int, top_k: int) -> float:
    """MoE 专家稀疏比（仅专家维度，不含注意力/词表）。"""
    return n_experts / max(top_k, 1)


__all__ = [
    "MoEConfig",
    "RouterOutput",
    "Router",
    "ExpertFFN",
    "MoELayer",
    "sparsity_from_config",
]
