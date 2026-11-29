"""全链路自检（doctor）。

跑一遍端到端冒烟：硬件画像 -> 架构 -> MLA/DSA/IndexShare/MoE -> 架构搜索 ->
集群切分 -> 训练预估 -> 基准。任何一环失败立即报错退出。
"""
from __future__ import annotations

import sys
from typing import List

from .version import __version__
from .hardware import get_hardware, ascend_910c
from .arch import xing41_preview, xing41_deep_narrow
from .mla import kv_compression_ratio
from .dsa import DSA, DSAConfig
from .indexshare import IndexShareScheduler, IndexShareConfig
from .moe import MoELayer, MoEConfig
from .arch_search import search_wide_shallow
from .cluster import plan_parallelism
from .trainer import estimate_training
from .bench import run_bench
from .engine import prefill_speedup
from .utils import fmt


def _check(name: str, fn) -> None:
    try:
        fn()
        print(f"  ✅ {name}")
    except Exception as e:  # noqa: BLE001
        print(f"  ❌ {name}: {type(e).__name__}: {e}")
        raise


def _check_hw() -> None:
    hw = ascend_910c()
    hw.validate()
    print(f"      ridge={hw.ridge_point:.1f} flops/byte, "
          f"矩阵/向量={hw.compute_bound_ratio:.1f}x")


def _check_arch() -> None:
    spec = xing41_preview()
    spec.validate()
    print(f"      total={fmt(spec.total_params())} "
          f"active={fmt(spec.active_params())} "
          f"sparsity={spec.sparsity():.1f}x")


def _check_mla() -> None:
    q_dim, latent = 4096, 512
    r = kv_compression_ratio(q_dim, latent)
    full = 2 * q_dim * 2 * 262144 / (1 << 30)
    saved = full - latent * 2 * 262144 / (1 << 30)
    print(f"      压缩比={r:.1f}x, 256K 省 {saved:.1f} GiB")


def _check_dsa() -> None:
    dsa = DSA(DSAConfig())
    att = dsa.attended_count(262144)
    print(f"      256K 每查询只关注 {att}/262144 位置 ({att / 262144:.1%})")


def _check_indexshare() -> None:
    iss = IndexShareScheduler(IndexShareConfig(refresh=4))
    print(f"      L0 重建={iss.needs_refresh(0).refresh}, "
          f"L1 复用自 {iss.needs_refresh(1).reused_from}, "
          f"摊销 {iss.index_build_amortization():.0f}x")


def _check_moe() -> None:
    cfg = MoEConfig()
    moe = MoELayer(cfg)
    out, r = moe.forward([0.1] * cfg.hidden_size)
    print(f"      top1={r.top1}, 选中 {len(r.selected)}/{cfg.n_experts} 专家, "
          f"aux_loss={r.aux_loss:.4f}（玩具级机制演示）")


def _check_arch_search() -> None:
    spec = xing41_preview()
    cands = search_wide_shallow(spec, ascend_910c())
    best = cands[0]
    print(f"      最优={best.spec.name} 吞吐={best.throughput:.4f}(rel)")


def _check_cluster() -> None:
    plan = plan_parallelism(8192, 45, 256)
    print(f"      dp={plan.dp} tp={plan.tp} pp={plan.pp} ep={plan.ep} "
          f"合法={plan.valid}")


def _check_train() -> None:
    spec = xing41_preview()
    est = estimate_training(spec, ascend_910c(), tokens_per_step=8 * 4096)
    print(f"      MFU={est.mfu:.2%}, 吞吐={fmt(est.throughput)} tok/s")


def _check_bench() -> None:
    spec = xing41_preview()
    hw = ascend_910c()
    rep = run_bench(spec, hw)
    assert rep.all_passed, "基准硬校验未通过"
    print(f"      256K 加速={prefill_speedup(spec, hw, 262144):.2f}x")


def run_doctor() -> List[str]:
    print(f"wideforge v{__version__} — 全链路自检")
    _check("硬件画像（昇腾910C 矩阵强/向量弱）", _check_hw)
    _check("架构规格（285B/17B 量级）", _check_arch)
    _check("MLA 低秩 KV 压缩", _check_mla)
    _check("DSA 稀疏注意力", _check_dsa)
    _check("IndexShare 索引复用", _check_indexshare)
    _check("MoE 路由 + 稀疏激活", _check_moe)
    _check("wide-and-shallow 架构搜索", _check_arch_search)
    _check("8192 卡并行切分", _check_cluster)
    _check("训练吞吐预估", _check_train)
    _check("长上下文 Prefill 基准", _check_bench)
    print("\n✅ 全链路自检通过")
    return ["doctor OK"]


if __name__ == "__main__":
    try:
        run_doctor()
    except Exception:
        sys.exit(1)
