"""命令行入口。"""
from __future__ import annotations

import argparse
import sys

from .version import __version__
from .hardware import get_hardware, ascend_910c
from .arch import xing41_preview, get_arch
from .bench import run_bench, format_bench
from .utils import fmt


def cmd_doctor(_args) -> int:
    from .doctor import run_doctor
    run_doctor()
    return 0


def cmd_bench(args) -> int:
    spec = get_arch(args.arch) if args.arch else xing41_preview()
    hw = get_hardware(args.hw) if args.hw else ascend_910c()
    print(format_bench(run_bench(spec, hw)))
    return 0


def cmd_arch(args) -> int:
    from .arch_search import search_wide_shallow
    hw = get_hardware(args.hw) if args.hw else ascend_910c()
    spec = xing41_preview()
    print(f"wide-and-shallow 搜索（硬件={hw.name}，总参≈{fmt(spec.total_params())}）")
    print(f"{'候选':<20} {'层数':>4} {'隐层':>6} {'吞吐(rel)':>10}")
    for c in search_wide_shallow(spec, hw):
        print(f"{c.spec.name:<20} {c.spec.n_layers:>4} {c.spec.hidden_size:>6} "
              f"{c.throughput:>10.4f}")
    return 0


def cmd_mla(args) -> int:
    from .mla import kv_compression_ratio, MLAConfig
    q_dim = args.qdim or 4096
    d = args.latent or 512
    r = kv_compression_ratio(q_dim, d)
    print(f"MLA KV 压缩比 = (2*{q_dim})/{d} = {r:.1f}x")
    for seq in (4096, 65536, 262144, 1048576):
        full = 2 * q_dim * 2 * seq / (1 << 30)
        latent = d * 2 * seq / (1 << 30)
        print(f"  seq={seq:>7}: 完整 {full:>6.1f} GiB -> 潜在 {latent:>6.2f} GiB "
              f"(省 {full - latent:>6.1f} GiB)")
    return 0


def cmd_moe(args) -> int:
    from .moe import MoEConfig, MoELayer, sparsity_from_config
    from .arch import xing41_preview
    cfg = MoEConfig()
    layer = MoELayer(cfg)
    out, r = layer.forward([0.0] * cfg.hidden_size)
    spec = xing41_preview()
    print(f"MoE（玩具级机制演示）: {cfg.n_experts} 专家 / top_k={cfg.top_k}")
    print(f"  top1 专家={r.top1}, 选中 {len(r.selected)} 个, 负载均衡损失={r.aux_loss:.4f}")
    print(f"  每 token 专家 FLOPs={fmt(layer.flops_per_token())}")
    print(f"Xing 规模: {spec.n_experts} 专家 / top_k={spec.top_k} / "
          f"专家稀疏比={sparsity_from_config(spec.n_experts, spec.top_k):.1f}x / "
          f"整模型稀疏比={spec.sparsity():.1f}x")
    return 0


def cmd_engine(args) -> int:
    from .engine import prefill_sweep, prefill_speedup
    spec = xing41_preview()
    hw = ascend_910c()
    print("长上下文 Prefill 吞吐（baseline vs proposed）:")
    print(f"{'seq':>8} {'加速比':>8}")
    for seq, _, _, sp in prefill_sweep(spec, hw):
        print(f"{seq:>8} {sp:>8.2f}x")
    return 0


def cmd_train(args) -> int:
    from .trainer import estimate_training
    from .cluster import plan_parallelism
    spec = xing41_preview()
    hw = ascend_910c()
    plan = plan_parallelism(hw.n_devices, spec.n_layers, spec.n_experts)
    est = estimate_training(spec, hw, tokens_per_step=8 * 4096)
    print(f"8192 卡训练预估: 切分 dp={plan.dp} tp={plan.tp} pp={plan.pp} ep={plan.ep}")
    print(f"  步耗时={est.step_time:.2f}s, 吞吐={fmt(est.throughput)} tok/s, "
          f"MFU={est.mfu:.2%}, 空泡={est.bubble_ratio:.1%}")
    return 0


def cmd_serve(args) -> int:
    from .http import serve
    serve(args.host, args.port)
    return 0


def cmd_info(_args) -> int:
    spec = xing41_preview()
    hw = ascend_910c()
    print(f"wideforge v{__version__}")
    print(f"  架构: {spec.name} — {spec.n_layers} 层 × {spec.hidden_size} 隐层")
    print(f"  参数量: 总 {fmt(spec.total_params())} / 激活 {fmt(spec.active_params())} "
          f"/ 稀疏 {spec.sparsity():.1f}x")
    print(f"  硬件: {hw.name} — 矩阵 {hw.matrix_tflops:.0f} TFLOPs / 向量 "
          f"{hw.vector_tflops:.0f} TFLOPs / 带宽 {hw.mem_bandwidth_gbps:.0f} GB/s")
    print(f"  组件: MoE + MLA + DSA + IndexShare")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="wideforge",
                                description="千亿级 MoE 大模型架构协同设计与长上下文推理引擎")
    p.add_argument("--version", action="version", version=f"wideforge {__version__}")
    sub = p.add_subparsers(dest="cmd")

    sub.add_parser("doctor", help="全链路自检")
    sub.add_parser("info", help="打印架构/硬件概览")

    b = sub.add_parser("bench", help="运行长上下文 Prefill 基准")
    b.add_argument("--arch")
    b.add_argument("--hw")

    a = sub.add_parser("arch", help="wide-and-shallow 架构搜索")
    a.add_argument("--hw")

    mla = sub.add_parser("mla", help="MLA KV 压缩收益")
    mla.add_argument("--qdim", type=int)
    mla.add_argument("--latent", type=int)

    sub.add_parser("moe", help="MoE 路由/稀疏激活")
    sub.add_parser("engine", help="Prefill 吞吐扫描")
    sub.add_parser("train", help="8192 卡训练预估")

    s = sub.add_parser("serve", help="启动 OpenAI 兼容 HTTP 服务")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {
        "doctor": cmd_doctor, "bench": cmd_bench, "arch": cmd_arch,
        "mla": cmd_mla, "moe": cmd_moe, "engine": cmd_engine,
        "train": cmd_train, "serve": cmd_serve, "info": cmd_info,
    }
    if args.cmd not in handlers:
        build_parser().print_help()
        return 0
    return handlers[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
