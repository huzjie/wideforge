"""模型架构规格（ArchSpec）与参数计算。

Xing4.1-Preview 的关键架构决策被建模成一张可枚举、可计算的规格表：
MoE（按需激活）+ MLA（低秩 KV 压缩）+ DSA（稀疏注意力）+ IndexShare（稀疏
索引复用）。本模块负责从规格算出「总参 / 激活参 / 稀疏比 / 每层 FLOPs」，
是架构协同设计与吞吐预估的地基。

参数口径：``total_params`` = 全部权重；``active_params`` = 单个 token 前向
实际参与计算的权重（注意力 + 路由 + top_k 专家 + 共享专家 + 词表）。
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

from .errors import ArchitectureError


@dataclass
class ArchSpec:
    name: str
    n_layers: int = 45
    hidden_size: int = 4096
    n_heads: int = 32
    head_dim: int = 128
    kv_latent_dim: int = 512          # MLA 低秩 KV 潜在维 d_c
    n_experts: int = 256
    top_k: int = 12
    expert_hidden: int = 3072
    shared_expert: bool = True
    vocab_size: int = 152064
    max_seq_len: int = 1_000_000
    rope_head_dim: int = 128
    # DSA / IndexShare 参数
    dsa_first_tokens: int = 64
    dsa_window_size: int = 1024
    dsa_top_r: int = 2048
    dsa_compression: int = 64
    indexshare_refresh: int = 4

    # ---- 参数量 ----
    @property
    def q_dim(self) -> int:
        return self.n_heads * self.head_dim

    def attention_params(self) -> int:
        h = self.hidden_size
        d = self.kv_latent_dim
        qd = self.q_dim
        # W_q + W_dkv(down) + W_uk + W_uv + W_o
        return qd * h + h * d + d * qd + d * qd + qd * h

    def expert_params(self, n: int) -> int:
        """n 个专家 FFN 的参数（W1 + W2）。"""
        return n * 2 * self.hidden_size * self.expert_hidden

    def router_params(self) -> int:
        return self.hidden_size * self.n_experts

    def moe_params(self) -> int:
        shared = self.expert_params(1) if self.shared_expert else 0
        return self.router_params() + self.expert_params(self.n_experts) + shared

    def per_layer_params(self) -> int:
        return self.attention_params() + self.moe_params()

    def embedding_params(self) -> int:
        return self.vocab_size * self.hidden_size

    def total_params(self) -> int:
        return self.n_layers * self.per_layer_params() + self.embedding_params()

    def active_params(self) -> int:
        active_experts = self.expert_params(self.top_k)
        active_shared = self.expert_params(1) if self.shared_expert else 0
        per_layer = (
            self.attention_params()
            + self.router_params()
            + active_experts
            + active_shared
        )
        return self.n_layers * per_layer + self.embedding_params()

    def sparsity(self) -> float:
        """总参 / 激活参（越大越稀疏）。"""
        return self.total_params() / max(self.active_params(), 1)

    # ---- 每 token 每层 FLOPs（前向，约 2*MACs） ----
    def attn_flops_per_token(self, attended: int) -> float:
        return 2.0 * attended * self.q_dim

    def ffn_flops_per_token(self) -> float:
        """MoE 激活专家 + 共享专家的 FFN FLOPs。"""
        n = self.top_k + (1 if self.shared_expert else 0)
        return n * 2.0 * self.hidden_size * self.expert_hidden

    def to_dict(self) -> dict:
        return asdict(self)

    def validate(self) -> None:
        if self.n_layers < 1 or self.hidden_size < 1:
            raise ArchitectureError("层数/隐层维必须为正")
        if self.n_experts < self.top_k:
            raise ArchitectureError("专家数必须 >= top_k")
        if self.kv_latent_dim >= 2 * self.q_dim:
            raise ArchitectureError("MLA 潜在维应小于完整 KV 维，否则无压缩收益")


# --------------------------------------------------------------------------- #
# 预置规格（数值为「量级一致」示意，非字节级复刻）
# --------------------------------------------------------------------------- #
def xing41_preview() -> ArchSpec:
    """Xing4.1-Preview 示意：45 层 × 4096 隐层，285B 总参 / 17B 激活量级。"""
    return ArchSpec(name="xing4.1-preview")


def xing41_deep_narrow() -> ArchSpec:
    """对照组：60 层 × 更窄隐层，保持相近总参，用于 wide-vs-shallow 对比。"""
    return ArchSpec(
        name="xing4.1-deep-narrow",
        n_layers=60,
        hidden_size=3547,
        n_heads=32,
        head_dim=112,
        kv_latent_dim=448,
        n_experts=256,
        top_k=12,
        expert_hidden=2662,
    )


PRESETS = {
    "xing4.1-preview": xing41_preview,
    "xing4.1-deep-narrow": xing41_deep_narrow,
}


def get_arch(name: str) -> ArchSpec:
    key = name.lower()
    if key not in PRESETS:
        raise ArchitectureError(f"未知架构规格 '{name}'，可用: {sorted(PRESETS)}")
    return PRESETS[key]()


__all__ = ["ArchSpec", "xing41_preview", "xing41_deep_narrow", "PRESETS", "get_arch"]
