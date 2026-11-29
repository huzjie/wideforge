# CLI 参考

```bash
python -m wideforge doctor    # 全链路自检
python -m wideforge info      # 架构/硬件概览
python -m wideforge bench     # 长上下文 Prefill 基准
python -m wideforge arch      # wide-and-shallow 搜索
python -m wideforge mla       # MLA KV 压缩收益（--qdim/--latent 可调）
python -m wideforge moe       # MoE 路由/稀疏激活
python -m wideforge engine    # Prefill 吞吐扫描
python -m wideforge train     # 8192 卡训练预估
python -m wideforge serve     # OpenAI 兼容 HTTP（--port 可调）
```
