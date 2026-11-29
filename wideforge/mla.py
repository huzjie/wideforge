"""多头潜在注意力（Multi-head Latent Attention, MLA）。

核心思想：把每个 token 的 KV 压成一个低秩潜在向量 ``c_kv``（维度 d_c），
推理时缓存只存这个潜在向量；需要注意力时再用上投影矩阵把它还原成 K / V。
显存省的是「KV 缓存」，带宽省的是「每步搬运 KV」——在显存带宽受限的硬件
（如昇腾 910C）上收益尤其明显。

KV 压缩比 = 完整 KV 字节 / 潜在 KV 字节 = (2 * q_dim) / d_c。
Xing4.1-Preview 示意下 = (2 * 4096) / 512 = 16 倍。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from .errors import ShapeError
from .rope import apply_rope


@dataclass
class MLAConfig:
    # 玩具级配置，演示低秩 KV 压缩**机制**；真实压缩比用 kv_compression_ratio()
    # 按 Xing 规模（q_dim=4096 / latent=512）直接算，不物化权重。
    hidden_size: int = 64
    n_heads: int = 8
    head_dim: int = 8
    kv_latent_dim: int = 16
    rope_head_dim: int = 8

    @property
    def q_dim(self) -> int:
        return self.n_heads * self.head_dim


@dataclass
class KVState:
    """潜在 KV 缓存：只存每 token 的低秩潜在向量 + 解耦位置键。"""
    latent: List[List[float]] = field(default_factory=list)      # [seq, d_c]
    rope_keys: List[List[float]] = field(default_factory=list)   # [seq, rope_dim]

    def __len__(self) -> int:
        return len(self.latent)

    def append(self, c_kv: List[float], rope_key: List[float]) -> None:
        self.latent.append(c_kv)
        self.rope_keys.append(rope_key)


class MLA:
    """确定性 MLA 注意力实现（纯 Python，用于验证压缩/带宽收益与正确性）。"""

    def __init__(self, cfg: MLAConfig, seed: int = 0):
        self.cfg = cfg
        self._seed = seed
        # 确定性伪权重（用于演示，真实部署换成训练好的投影矩阵）
        import random
        rng = random.Random(seed)

        def mat(rows: int, cols: int) -> List[List[float]]:
            return [[rng.uniform(-1, 1) / (cols ** 0.5) for _ in range(cols)]
                    for _ in range(rows)]

        h, d, qd = cfg.hidden_size, cfg.kv_latent_dim, cfg.q_dim
        self.w_dkv = mat(d, h)          # 下投影：h -> c_kv
        self.w_uk = mat(qd, d)          # 上投影：c_kv -> K
        self.w_uv = mat(qd, d)          # 上投影：c_kv -> V
        self.w_q = mat(qd, h)           # query
        self.w_o = mat(h, qd)           # output

    # ---- 线性层 ----
    def _proj(self, w: List[List[float]], x: List[float]) -> List[float]:
        return [sum(wij * xj for wij, xj in zip(row, x)) for row in w]

    def encode_kv(self, h: List[float], pos: int) -> KVState:
        """把一个 token 的隐状态压缩为潜在 KV（增量写缓存）。"""
        c_kv = self._proj(self.w_dkv, h)
        k_full = self._proj(self.w_uk, c_kv)
        # 解耦 RoPE：只对 query/key 的位置分量施加，不污染潜在向量
        rope_key = apply_rope(k_full[: self.cfg.rope_head_dim], pos)
        return KVState([c_kv], [rope_key])

    def query(self, h: List[float], pos: int) -> List[float]:
        q = self._proj(self.w_q, h)
        # query 同样只对位置分量施加 RoPE（与 rope_key 对齐）
        q[: self.cfg.rope_head_dim] = apply_rope(
            q[: self.cfg.rope_head_dim], pos)
        return q

    # ---- 收益度量 ----
    def kv_bytes_per_token(self) -> float:
        """每个 token 的潜在 KV 字节数。"""
        return self.cfg.kv_latent_dim * 2

    def full_kv_bytes_per_token(self) -> float:
        """MHA 完整 KV 每 token 字节数（K + V 各 q_dim）。"""
        return 2 * self.cfg.q_dim * 2

    def kv_compression_ratio(self) -> float:
        return self.full_kv_bytes_per_token() / self.kv_bytes_per_token()

    def kv_memory_for_seq(self, seq: int) -> dict:
        """给定序列长度，返回完整/潜在 KV 显存占用（GB）。"""
        full = self.full_kv_bytes_per_token() * seq / (1 << 30)
        latent = self.kv_bytes_per_token() * seq / (1 << 30)
        return {"full_gb": full, "latent_gb": latent,
                "saved_gb": full - latent, "ratio": self.kv_compression_ratio()}


def kv_compression_ratio(q_dim: int, latent_dim: int) -> float:
    """直接计算：完整 KV（2*q_dim）/ 潜在 KV（latent_dim）。"""
    if latent_dim <= 0:
        raise ShapeError("latent_dim 必须为正")
    return (2.0 * q_dim) / latent_dim


__all__ = ["MLAConfig", "KVState", "MLA", "kv_compression_ratio"]
