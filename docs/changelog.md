# 变更日志

## 1.0.0
- 硬件画像（昇腾/H100/A100）+ Roofline 拐点
- ArchSpec：285B/17B 量级参数与 FLOPs 计算
- MoE 路由 + 稀疏激活 + 负载均衡
- MLA 低秩 KV 压缩（16x）
- DSA 稀疏注意力 + IndexShare 索引复用
- wide-and-shallow 架构协同搜索
- 8192 卡并行切分 + 训练预估（MFU）
- 长上下文 Prefill 基准 + 五条硬校验
- OpenAI 兼容 HTTP + CLI + Docker/K8s/Helm/CI
