"""任务包3 定向测试：流式接收与中断（本机假服务端，零外网）。

验证：
- 流式分片能被正确拼成完整内容（Spark/OpenAI 兼容 SSE 格式）；
- 取消在中途立即生效（不等待整包返回）。
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ocr_agent.agent.llm import LlmClient, LlmError


class _Handler(BaseHTTPRequestHandler):
    chunks: int = 3
    delay: float = 0.0
    silent: bool = False   # 只建立连接、不发任何分片（模拟模型长时间思考）
    payload_parts: list[str] = ["{\"items\":", " []}"]

    def log_message(self, *_args) -> None:  # 静默
        return

    def do_POST(self) -> None:  # noqa: N802 - http.server 约定
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if self.silent:
            time.sleep(5.0)  # 不给任何数据：取消必须由看门狗断开
            return
        for index in range(self.chunks):
            piece = self.payload_parts[min(index, len(self.payload_parts) - 1)]
            data = {"choices": [{"delta": {"content": piece}}]}
            self.wfile.write(f"data: {json.dumps(data)}\n\n".encode())
            self.wfile.flush()
            if self.delay:
                time.sleep(self.delay)
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


@pytest.fixture()
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd
    httpd.shutdown()


def _client(httpd) -> LlmClient:
    port = httpd.server_address[1]
    return LlmClient(api_base=f"http://127.0.0.1:{port}/v2", model="m",
                     api_key="k", timeout_s=10)


def test_stream_collects_content(server):
    _Handler.chunks = 2
    _Handler.delay = 0.0
    client = _client(server)
    try:
        reply = client.chat([{"role": "user", "content": "x"}], stream=True)
    finally:
        client.close()
    assert json.loads(reply.content) == {"items": []}


def test_stream_cancel_is_immediate(server):
    _Handler.chunks = 40
    _Handler.delay = 0.2  # 约 8 秒才能收完
    client = _client(server)
    cancelled = threading.Event()
    threading.Timer(0.3, cancelled.set).start()
    started = time.perf_counter()
    try:
        with pytest.raises(LlmError) as exc_info:
            client.chat([{"role": "user", "content": "x"}], stream=True,
                        cancel_check=cancelled.is_set)
        elapsed = time.perf_counter() - started
    finally:
        client.close()
    assert exc_info.value.code == "LLM_CANCELLED"
    assert elapsed < 2.0, f"取消应立即生效，实际 {elapsed:.2f}s"


def test_cancel_when_server_sends_nothing(server):
    """服务端一个分片都不发时，取消仍要立即中断（不能等读超时）。"""
    _Handler.silent = True
    _Handler.chunks = 1
    _Handler.delay = 0.0
    client = _client(server)
    cancelled = threading.Event()
    threading.Timer(0.3, cancelled.set).start()
    started = time.perf_counter()
    try:
        with pytest.raises(LlmError) as exc_info:
            client.chat([{"role": "user", "content": "x"}], stream=True,
                        cancel_check=cancelled.is_set)
        elapsed = time.perf_counter() - started
    finally:
        client.close()
        _Handler.silent = False
    assert exc_info.value.code == "LLM_CANCELLED"
    assert elapsed < 2.0, f"静默流也必须立即取消，实际 {elapsed:.2f}s"
