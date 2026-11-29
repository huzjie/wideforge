# wideforge — 千亿级 MoE 大模型架构协同设计与长上下文推理引擎

> **把一个热点背后的「架构决策」量化成可运行、可复现的工程**：中国电信开源
> Xing4.1-Preview（285B MoE，8192 张昇腾 910C 训出）的技术报告，把
> **wide-and-shallow 架构 + MoE + MLA + DSA + IndexShare** 这套组合讲成了
> 「施工图纸」。本仓库把这套图纸落成零依赖、填配置就能跑的引擎——不物化
> 285B 权重，但把参数、FLOPs、KV 压缩、稀疏加速、吞吐预估全部**算准、算对**。

[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![零依赖](https://img.shields.io/badge/deps-zero-brightgreen)](#)

## 一句话说清

**在「矩阵强、向量弱、带宽受限」的国产算力上，千亿 MoE 模型应该长成「宽而浅」**——
宽专家喂饱矩阵单元，浅层数省向量与串行开销，MLA 压显存，DSA 砍注意力算力，
IndexShare 摊薄索引开销。本仓库把这些判断变成可复现的数字。

## 核心结论（都是能复现的）

| 结论 | 数字 | 命令 |
|---|---|---|
| 宽而浅 vs 窄而深（总参不变） | 昇腾上训练吞吐 **+10%**、均衡硬件仅 +7% | `python -m wideforge arch` |
| MLA 低秩 KV 压缩 | **16×**（2·q_dim/d_c） | `python -m wideforge mla` |
| DSA 稀疏注意力 | 256K 每个查询只看 5.4% 位置 | `python -m wideforge engine` |
| 长上下文 Prefill 加速 | 256K **≈4.2×**、1M **≈16×**（论文 4.68× 同量级） | `python -m wideforge bench` |
| MoE 稀疏比 | **17.1×**（285B/17B） | `python -m wideforge info` |

## 快速开始

```bash
git clone https://github.com/huzjie/wideforge.git && cd wideforge
python -m wideforge doctor   # 全链路自检（零依赖，秒出）
python -m wideforge bench    # 基准 + 五条硬校验
python -m wideforge serve    # OpenAI 兼容 HTTP（:8000）
```

一个最小可运行片段：

```python
from wideforge import xing41_preview, ascend_910c, prefill_speedup
print(prefill_speedup(xing41_preview(), ascend_910c(), 262144))  # 4.2x
```

## 五大组件

| 组件 | 解决的问题 | 关键数字 |
|---|---|---|
| **MoE** | 千亿参数 ≠ 每 token 全量计算 | 256 专家 / top_k 激活 / 稀疏 17× |
| **MLA** | KV 缓存显存/带宽黑洞 | 低秩潜在向量 512 维 / 16× 压缩 |
| **DSA** | O(seq²) 注意力 | 句首+窗口+压缩分支+top-r / 5.4% |
| **IndexShare** | 建稀疏索引太贵 | 每 4 层刷新、中间 3 层复用 |
| **ArchSearch** | 架构凭空设计 | 宽而浅在昇腾 +10% |

## 可复用工程技巧（照抄就能用）

1. **Roofline 拐点判瓶颈**：`ridge = 矩阵算力/带宽`，把显存字节换算成等价
   FLOPs，才能判断「到底卡在算力还是带宽」——这是所有吞吐预估的地基。
2. **稀疏加速的上限由注意力占比决定**：注意力占 baseline 78% 时，理论上限
   ≈ 4.6×。想再快只能动 FFN/显存，别在注意力上死磕。
3. **宽而浅 = 宽专家喂矩阵 + 浅层数省向量**：两个收益同向，但只在
   「矩阵强/向量弱」硬件上同时成立；均衡硬件上差距会缩小。
4. **RoPE 别进低秩潜在向量**：位置信息混进 c_kv 就无法低秩压缩，MLA 的
   RoPE 必须只作用在解耦位置分量上。
5. **确定性可训练 mock**：玩具级 MoE/MLA 用固定 seed，不接真实权重也能
   验证「路由→稀疏激活→负载均衡」完整链路，评测口径统一。

## 接真实模型

本项目是**架构决策的量化引擎**，不物化 285B 权重（那需要真实集群）。把
`ArchSpec` 字段换成你的真实配置，所有下游（参数/FLOPs/压缩比/稀疏比/吞吐
预估/架构搜索）自动更新；玩具级 `MoE/MLA` 前向换成训练好的投影矩阵即可。

## 目录结构

```
wideforge/
├── wideforge/          # 核心包（纯 Python 零依赖）
│   ├── hardware.py     # 硬件画像 + Roofline 拐点
│   ├── arch.py         # 架构规格 + 参数/FLOPs
│   ├── moe.py          # MoE 路由 + 稀疏激活
│   ├── mla.py          # 多头潜在注意力 + KV 压缩
│   ├── dsa.py          # 稀疏注意力
│   ├── indexshare.py   # 索引复用调度
│   ├── arch_search.py  # wide-and-shallow 搜索
│   ├── engine.py       # Roofline 吞吐预估
│   ├── cluster.py      # 8192 卡并行切分
│   ├── trainer.py      # 训练 MFU 预估
│   ├── bench.py        # 基准 + 硬校验
│   └── http.py / cli.py
├── tests/              # 70+ 单测
├── docs/               # 18 篇技术文档
├── examples/           # 10 个可运行示例
├── configs/            # 架构/硬件/集群配置
├── prompts/ recipes/   # 提示词模板 + 可复用配方
└── deploy/             # Docker/K8s/Helm/CI
```

## License

[MIT](LICENSE)
