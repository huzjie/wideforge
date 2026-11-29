# Roofline 吞吐模型

## 思想

把一次 Prefill 的耗时拆成「算力项 + 显存项」，用拐点 `ridge = 矩阵算力 /
带宽` 把字节换算成等价 FLOPs，从而在不跑真实集群的前提下判断 bottleneck。

## 公式（每 token 每层，flop 等价）

```
work = 权重加载(ridge·总参字节/seq)
     + 注意力(2·attended·q_dim)
     + MoE FFN(2·hidden·eh·(top_k+shared))
     + 建索引(seq·log2(seq)/refresh)
     + KV搬运(ridge·潜在KV字节)
```

## 结论

- 短上下文：权重加载（摊薄到 token）主导 → 稀疏化收益小；
- 长上下文：注意力主导 → DSA 收益释放；
- 加速比上限由「注意力占比」决定：注意力占 baseline 78% 时，理论上限 ≈ 4.6x。
