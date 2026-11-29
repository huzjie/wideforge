"""硬件画像（Hardware Profile）。

把「不同硬件的算力 / 带宽特征」抽象成一张画像，后续所有架构决策与吞吐
预估都基于这张画像——这正是 Xing4.1-Preview 架构协同设计的起点：**先摸清
自己跑在什么硬件上，再定模型长什么样**。

昇腾 910C 的特征：矩阵计算（matmul）很强，向量计算（归一化/softmax/路由）
和显存带宽相对受限。于是「加宽专家、减少层数」能换来更大矩阵块 + 更少串行
/向量开销——这是 wide-and-shallow 的物理来源。
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

from .errors import HardwareError


@dataclass
class HardwareProfile:
    """硬件能力画像。所有吞吐类字段单位：每秒多少（T=1e12, G=1e9）。"""

    name: str
    matrix_tflops: float          # BF16/FP16 稠密 matmul 算力（TFLOPS）
    vector_tflops: float          # 向量/elementwise 算力（归一化、激活、softmax）
    mem_bandwidth_gbps: float     # HBM 显存带宽（GB/s）
    hbm_capacity_gb: float        # 单卡显存容量（GB）
    n_devices: int = 1            # 设备数量（单机/集群）
    interconnect_gbps: float = 0.0  # 设备间通信带宽（GB/s），全归约用
    bytes_per_param: int = 2      # 参数精度字节数（BF16=2）
    notes: str = ""

    # ---- 派生量 ----
    @property
    def compute_bound_ratio(self) -> float:
        """矩阵算力 / 向量算力。值越大越「矩阵强、向量弱」。"""
        return self.matrix_tflops / max(self.vector_tflops, 1e-6)

    @property
    def ridge_point(self) -> float:
        """Roofline 拐点（flops/byte）。矩阵算力 / 显存带宽。

        每个字节的显存搬运「等价于」多少浮点算力，是判断 compute-bound 还是
        memory-bound 的核心判据。
        """
        return (self.matrix_tflops * 1e12) / (self.mem_bandwidth_gbps * 1e9)

    def matrix_time(self, flops: float) -> float:
        """执行 flops 次矩阵运算的耗时（秒）。"""
        return flops / (self.matrix_tflops * 1e12)

    def vector_time(self, flops: float) -> float:
        """执行 flops 次向量运算的耗时（秒）。"""
        return flops / (self.vector_tflops * 1e12)

    def transfer_time(self, nbytes: float) -> float:
        """搬运 nbytes 字节的耗时（秒）。"""
        return nbytes / (self.mem_bandwidth_gbps * 1e9)

    def to_dict(self) -> dict:
        return asdict(self)

    def validate(self) -> None:
        if self.matrix_tflops <= 0 or self.vector_tflops <= 0:
            raise HardwareError(f"算力必须为正: {self.name}")
        if self.mem_bandwidth_gbps <= 0 or self.hbm_capacity_gb <= 0:
            raise HardwareError(f"带宽/容量必须为正: {self.name}")
        if self.n_devices < 1:
            raise HardwareError(f"设备数必须 >= 1: {self.name}")


# --------------------------------------------------------------------------- #
# 预置画像（数值为「典型量级示意」，用于架构对比，非实测规格）
# --------------------------------------------------------------------------- #
def ascend_910c() -> HardwareProfile:
    """昇腾 910C：矩阵强、向量与带宽相对受限（wide-and-shallow 的适配对象）。"""
    return HardwareProfile(
        name="ascend-910c",
        matrix_tflops=376.0,
        vector_tflops=40.0,
        mem_bandwidth_gbps=3200.0,
        hbm_capacity_gb=64.0,
        n_devices=8192,
        interconnect_gbps=200.0,
        notes="国产算力：矩阵算力强、向量/带宽弱，适合 wide-and-shallow",
    )


def nvidia_h100() -> HardwareProfile:
    """NVIDIA H100：矩阵与向量都较强，作为「均衡硬件」对照。"""
    return HardwareProfile(
        name="nvidia-h100",
        matrix_tflops=989.0,
        vector_tflops=160.0,
        mem_bandwidth_gbps=3350.0,
        hbm_capacity_gb=80.0,
        n_devices=8192,
        interconnect_gbps=450.0,
        notes="均衡硬件：矩阵/向量/带宽都强，作为对照",
    )


def nvidia_a100() -> HardwareProfile:
    return HardwareProfile(
        name="nvidia-a100",
        matrix_tflops=312.0,
        vector_tflops=19.5,
        mem_bandwidth_gbps=2039.0,
        hbm_capacity_gb=80.0,
        n_devices=1,
        interconnect_gbps=600.0,
        notes="上一代旗舰，单卡画像",
    )


PRESETS = {
    "ascend-910c": ascend_910c,
    "nvidia-h100": nvidia_h100,
    "nvidia-a100": nvidia_a100,
}


def get_hardware(name: str) -> HardwareProfile:
    key = name.lower()
    if key not in PRESETS:
        raise HardwareError(f"未知硬件画像 '{name}'，可用: {sorted(PRESETS)}")
    return PRESETS[key]()


__all__ = [
    "HardwareProfile",
    "ascend_910c",
    "nvidia_h100",
    "nvidia_a100",
    "PRESETS",
    "get_hardware",
]
