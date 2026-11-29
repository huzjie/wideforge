# 配方：wide-and-shallow 架构搜索

```python
from wideforge import xing41_preview, ascend_910c
from wideforge.arch_search import search_wide_shallow

for c in search_wide_shallow(xing41_preview(), ascend_910c()):
    print(c.spec.name, c.spec.n_layers, c.spec.expert_hidden, f"{c.throughput:.1f}")
```

**复用要点**：保持总参不变 → 反解 expert_hidden；吞吐 = 矩阵项（block 效率）
+ 向量/串行项（随层数线性）；宽浅在矩阵强/向量弱硬件上增益更大。
