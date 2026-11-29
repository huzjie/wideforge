# 配方：KV 压缩收益

```python
from wideforge import kv_compression_ratio
r = kv_compression_ratio(q_dim=4096, latent_dim=512)
print(f"KV 压缩比 {r:.1f}x")  # 16x
```

**复用要点**：压缩比 = 2·q_dim/d_c；RoPE 不进潜在向量；256K 上下文省约 3.8GiB。
