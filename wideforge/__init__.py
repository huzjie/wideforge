"""wideforge — 千亿级 MoE 大模型架构协同设计与长上下文推理引擎。

面向「国产算力上搭千亿级 MoE 大模型」的施工图纸：把 Xing4.1-Preview 的
架构决策（wide-and-shallow / MoE / MLA / DSA / IndexShare）工程化成一套
零依赖、可运行、可复现的框架。
"""
from .version import __version__
from .hardware import HardwareProfile, ascend_910c, nvidia_h100, nvidia_a100
from .arch import ArchSpec, xing41_preview, xing41_deep_narrow
from .mla import MLA, MLAConfig, KVState, kv_compression_ratio
from .dsa import DSA, DSAConfig, SparseIndex
from .indexshare import IndexShareScheduler, IndexShareConfig
from .moe import MoEConfig, MoELayer, Router, ExpertFFN
from .engine import (prefill_breakdown, prefill_throughput, prefill_speedup,
                     prefill_sweep)
from .arch_search import search_wide_shallow
from .cluster import plan_parallelism, ParallelPlan
from .trainer import estimate_training
from .bench import run_bench, BenchReport

__all__ = [
    "__version__",
    "HardwareProfile", "ascend_910c", "nvidia_h100", "nvidia_a100",
    "ArchSpec", "xing41_preview", "xing41_deep_narrow",
    "MLA", "MLAConfig", "KVState", "kv_compression_ratio",
    "DSA", "DSAConfig", "SparseIndex",
    "IndexShareScheduler", "IndexShareConfig",
    "MoEConfig", "MoELayer", "Router", "ExpertFFN",
    "prefill_breakdown", "prefill_throughput", "prefill_speedup", "prefill_sweep",
    "search_wide_shallow", "plan_parallelism", "ParallelPlan",
    "estimate_training", "run_bench", "BenchReport",
]
