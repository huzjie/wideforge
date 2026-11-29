# API 参考（公开导出）

```python
import wideforge

wideforge.xing41_preview()        # ArchSpec
wideforge.ascend_910c()           # HardwareProfile
wideforge.kv_compression_ratio(q, d)
wideforge.prefill_speedup(spec, hw, seq)
wideforge.prefill_sweep(spec, hw)
wideforge.search_wide_shallow(spec, hw)
wideforge.plan_parallelism(n, layers, experts)
wideforge.estimate_training(spec, hw, tokens_per_step=...)
wideforge.run_bench(spec, hw)     # BenchReport
```

详细签名见各模块 docstring。
