# 配方：Prefill 加速比预估

```python
from wideforge import xing41_preview, ascend_910c, prefill_sweep
for seq, _, _, sp in prefill_sweep(xing41_preview(), ascend_910c()):
    print(seq, f"{sp:.2f}x")
```

**复用要点**：Roofline 把字节换算成等价 FLOPs；加速比上限由注意力占比决定。
