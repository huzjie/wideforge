# 配方：MoE 负载均衡

```python
from wideforge import MoEConfig, MoELayer
from wideforge.metrics import expert_utilization

cfg = MoEConfig()
layer = MoELayer(cfg)
_, r = layer.forward([0.1] * cfg.hidden_size)
print(f"选中 {len(r.selected)} 专家, aux_loss={r.aux_loss:.4f}")
```

**复用要点**：aux_loss 防专家忙闲不均；利用率 = 命中专家占比。
