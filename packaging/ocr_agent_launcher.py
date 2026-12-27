"""打包主程序入口（PyInstaller 引导脚本，任务包 7 T7-02）。

同一 exe 承担三种角色（由 ProcessManager 按参数派发）：
- 无参数：启动桌面工作台（自动拉起 API/Worker 子进程）；
- --serve-api：API 子进程（OCR_AGENT_API_PORT/OCR_AGENT_API_TOKEN 环境注入）；
- --run-worker：Worker 子进程。
"""
import sys

from ocr_agent.gui.__main__ import main

if __name__ == "__main__":
    sys.exit(main())
