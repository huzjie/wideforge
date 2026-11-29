# 配方：OpenAI 兼容服务

```bash
python -m wideforge serve --port 8000
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/metrics
```

**复用要点**：标准库 http.server 零依赖；/metrics 暴露加速比扫描。
