# 基准脚本

| 脚本 | 用途 |
|---|---|
| bench_prefill.py | 长上下文 Prefill 吞吐 + 每 token 开销分解 |
| bench_arch.py | wide-and-shallow 架构搜索（昇腾 vs H100） |
| bench_kv.py | MLA KV 压缩比随潜在维变化 |

均可用 `python benchmarks/<脚本>` 直接运行。
