# 快速开始

## 3 步跑通

```bash
# 1. 环境自检（纯 Python 零依赖）
python -m wideforge doctor

# 2. 看架构/硬件概览
python -m wideforge info

# 3. 跑长上下文 Prefill 基准
python -m wideforge bench
```

## 一个最小可运行示例

```python
from wideforge import xing41_preview, ascend_910c, prefill_speedup

spec = xing41_preview()      # 45 层 × 4096，285B/17B 量级
hw = ascend_910c()           # 昇腾 910C：矩阵强、向量弱

print("256K 上下文稀疏注意力加速比：", prefill_speedup(spec, hw, 262144))
```

## 接真实模型

本项目是**架构决策的量化引擎**：不物化 285B 权重（那需要真实集群），
而是把「参数、FLOPs、KV 压缩、稀疏注意、吞吐」这些量算准、算对。
接真实模型时，把 `ArchSpec` 的字段换成你的真实配置即可，所有下游
（参数量 / 压缩比 / 稀疏比 / 吞吐预估 / 架构搜索）自动跟着变。
