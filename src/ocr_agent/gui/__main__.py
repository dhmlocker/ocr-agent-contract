"""桌面应用入口：``python -m ocr_agent.gui``（开发）或打包后主程序。

打包（任务包 7 T7-02）：主 exe 同时承担子进程入口——
``主程序 --serve-api`` 启动 API、``主程序 --run-worker`` 启动 Worker；
由 ProcessManager 按 frozen 状态自动选择命令形态。
"""

from __future__ import annotations

import sys


def _dispatch_child(args: list[str]) -> int | None:
    """打包模式下的子进程分发：--serve-api / --run-worker。"""
    if "--serve-api" in args:
        from ocr_agent.api.__main__ import main as api_main

        return api_main()
    if "--run-worker" in args:
        from ocr_agent.worker.__main__ import main as worker_main

        return worker_main()
    return None


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    child = _dispatch_child(args)
    if child is not None:
        return child

    from PySide6.QtWidgets import QApplication

    from ocr_agent.gui.app import MainWindow
    from ocr_agent.gui.process_manager import ProcessManager

    app = QApplication(sys.argv[:1])
    app.setOrganizationName("ocr-agent-contract")
    app.setApplicationName("workbench")
    manager = ProcessManager()
    manager.start()
    window = MainWindow(manager)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
