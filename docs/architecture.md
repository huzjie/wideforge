# 架构总览

wideforge 把 Xing4.1-Preview 的架构决策拆成 5 个可量化组件 + 1 个硬件画像：

```
                    ┌─────────────────────────────┐
                    │   HardwareProfile（硬件画像） │
                    │  矩阵强/向量弱/带宽受限        │
                    └──────────────┬──────────────┘
                                   │ 协同设计
        ┌──────────────┬───────────┼───────────┬──────────────┐
        ▼              ▼           ▼           ▼              ▼
    MoE（稀疏激活）  MLA（KV压缩） DSA（稀疏注意力） IndexShare   ArchSearch
    285B/17B        16x 省显存     O(seq²)→O(seq)  索引4层复用    wide-shallow
```

## 模块职责

| 模块 | 职责 |
|---|---|
| `hardware.py` | 硬件画像 + Roofline 拐点 |
| `arch.py` | 架构规格 + 参数/FLOPs 计算 |
| `moe.py` | MoE 路由 + 稀疏激活 + 负载均衡 |
| `mla.py` | 多头潜在注意力 + KV 压缩 |
| `dsa.py` | 深度稀疏注意力 + 稀疏索引 |
| `indexshare.py` | 索引按层复用调度 |
| `arch_search.py` | wide-and-shallow 协同搜索 |
| `engine.py` | Roofline 吞吐预估 |
| `cluster.py` / `trainer.py` | 8192 卡切分 + 训练预估 |
| `bench.py` | 基准 + 硬校验 |

## 一条主线

所有组件服务同一个判断：**在「矩阵强、向量弱、带宽受限」的国产算力上，
千亿 MoE 模型应该长成「宽而浅」**——宽专家喂饱矩阵单元，浅层数省向量与
串行开销，MLA 压显存，DSA 砍注意力算力，IndexShare 摊薄索引开销。
