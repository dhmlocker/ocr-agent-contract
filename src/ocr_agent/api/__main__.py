"""API 进程入口：``python -m ocr_agent.api``。

必须由启动方提供 ``OCR_AGENT_API_PORT`` 与 ``OCR_AGENT_API_TOKEN``（缺令牌时
拒绝启动，fail closed）。可选 ``OCR_AGENT_PARENT_PID``：父进程退出时自动关闭，
防止 GUI 崩溃后遗留孤儿 API 进程。
"""

from __future__ import annotations

import sys
import threading
import time

import uvicorn

from ocr_agent import config
from ocr_agent.api import create_app


def main() -> int:
    port = config.api_port()
    token = config.api_token()
    if not token:
        print("[api] 缺少 OCR_AGENT_API_TOKEN，拒绝启动（fail closed）", file=sys.stderr)
        return 2

    app = create_app()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", access_log=False)
    )
    app.state.uvicorn_server = server

    parent = config.parent_pid()
    if parent is not None:

        def watch_parent() -> None:
            while not server.should_exit:
                if not config.parent_process_alive(parent):
                    print(f"[api] 父进程 {parent} 已退出，API 自动关闭", file=sys.stderr)
                    server.should_exit = True
                    return
                time.sleep(2.0)

        threading.Thread(target=watch_parent, name="parent-watchdog", daemon=True).start()

    print(f"[api] listening on 127.0.0.1:{port}", file=sys.stderr)
    server.run()
    print("[api] stopped", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
