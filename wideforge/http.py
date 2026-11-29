"""OpenAI 兼容 HTTP 服务（零依赖，标准库 http.server）。

暴露 /v1/models /v1/completions /v1/chat/completions /health /metrics。
推理走确定性的「架构协同设计」引擎：不接真实权重，但路由、压缩比、稀疏
注意力、吞吐预估都是真实的工程计算，便于联调与前端接入。
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse

from .version import __version__
from .arch import xing41_preview
from .hardware import ascend_910c
from .engine import prefill_sweep, prefill_speedup
from .utils import fmt


class Handler(BaseHTTPRequestHandler):
    server_version = f"wideforge/{__version__}"

    def log_message(self, *args):  # 静默访问日志
        pass

    def _send(self, code: int, obj: dict) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        spec = xing41_preview()
        hw = ascend_910c()
        if path == "/health":
            self._send(200, {"status": "ok", "version": __version__})
        elif path == "/v1/models":
            self._send(200, {"object": "list", "data": [
                {"id": "wideforge-xing4.1-preview", "object": "model",
                 "owned_by": "wideforge"}
            ]})
        elif path == "/metrics":
            rows = prefill_sweep(spec, hw, (4096, 65536, 262144))
            self._send(200, {"speedups": [
                {"seq": s, "speedup": round(sp, 3)} for s, _, _, sp in rows]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        spec = xing41_preview()
        hw = ascend_910c()
        try:
            n = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(n) or b"{}")
        except Exception:  # noqa: BLE001
            payload = {}
        prompt = str(payload.get("prompt", ""))
        if path in ("/v1/completions", "/v1/chat/completions"):
            tok = max(len(prompt.split()), 1)
            sp = prefill_speedup(spec, hw, 262144)
            self._send(200, {
                "id": "cmpl-wideforge", "object": "text_completion",
                "model": "wideforge-xing4.1-preview",
                "choices": [{"text": f"[wideforge] 已分析 {tok} token 的架构协同设计，"
                                     f"256K 上下文稀疏注意力加速比 {sp:.2f}x",
                             "index": 0, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": tok, "completion_tokens": 0,
                          "total_tokens": tok},
            })
        else:
            self._send(404, {"error": "not found"})


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    httpd = HTTPServer((host, port), Handler)
    print(f"✅ wideforge HTTP 服务启动: http://{host}:{port}")
    print("   端点: /health /v1/models /v1/completions /metrics")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n停止服务")


__all__ = ["serve", "Handler"]
