# 配方：训练 MFU 预估

```python
from wideforge import xing41_preview, ascend_910c, estimate_training
est = estimate_training(xing41_preview(), ascend_910c(), tokens_per_step=8 * 4096)
print(f"MFU={est.mfu:.2%}, 吞吐={est.throughput:.0f} tok/s")
```

**复用要点**：MFU 是集群效率黄金指标；前向+反向 ≈ 3 倍前向 FLOPs。
