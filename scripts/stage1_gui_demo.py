"""阶段 1 有头演示脚本：真实启动 GUI（含 API/Worker 子进程）。

流程：等待服务就绪 → 导入合成原生/扫描 PDF → 预览缩放翻页 → 启动模拟任务 →
运行中/完成截图 → 取消演示 → 关闭窗口并确认子进程无残留。
截图保存到 outputs/gui_shots/（Git 忽略）。仅使用阶段 0 合成样本。

说明：等待条件不假设文档/任务列表的初始数量（数据目录可能已有历史记录）；
任何失败路径都会经过 finally 关闭窗口并清理子进程。
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

os.environ.pop("QT_QPA_PLATFORM", None)  # 有头运行

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from ocr_agent.gui.app import MainWindow
from ocr_agent.gui.process_manager import ProcessManager

SHOTS = REPO_ROOT / "outputs" / "gui_shots"
NATIVE = REPO_ROOT / "tests" / "fixtures" / "synthetic_contract_native.pdf"
SCANNED = REPO_ROOT / "tests" / "fixtures" / "synthetic_contract_scanned.pdf"


class StepFail(RuntimeError):
    pass


def wait_until(app: QApplication, predicate, timeout_s: float, step: float = 0.1) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(step)
    return False


def shot(app: QApplication, window: MainWindow, name: str) -> None:
    SHOTS.mkdir(parents=True, exist_ok=True)
    app.processEvents()
    window.grab().save(str(SHOTS / name))
    print(f"[demo] 截图 -> {name}", flush=True)


def require(ok: bool, message: str) -> None:
    if not ok:
        raise StepFail(message)


def main() -> int:
    app = QApplication(sys.argv)
    manager = ProcessManager()
    manager.start()
    window = MainWindow(manager)
    window.show()
    failures: list[str] = []
    cleaned = False

    try:
        require(wait_until(app, lambda: window.api_ready_flag() and window.worker_ready_flag(), 30),
                "API/Worker 未就绪")
        shot(app, window, "01_ready.png")

        window.import_pdf_path(NATIVE)
        require(wait_until(app, lambda: window.preview.has_rendered_page(), 25),
                f"原生样本导入/预览失败（error={window.error_text()[:80]!r}）")
        # 数据目录已有同名内容时 API 返回 exists 且不新增列表行（内容寻址去重），
        # 因此以"文档信息切换到目标文件"为准，而不是列表计数。
        window.import_pdf_path(SCANNED)
        require(wait_until(
            app, lambda: "synthetic_contract_scanned.pdf" in window.doc_info_label.text(), 25),
            "扫描样本导入失败")
        shot(app, window, "02_imported_two_docs.png")

        window.preview.set_zoom(1.5)
        window.preview.page_spin.setValue(2)
        wait_until(app, lambda: window.preview.current_page() == 2, 5)
        shot(app, window, "03_preview_zoom_p2.png")

        QTest.mouseClick(window.start_btn, Qt.MouseButton.LeftButton)
        require(wait_until(app, lambda: any(t["status"] == "running" for t in window._tasks), 20),
                "任务未进入运行状态")
        shot(app, window, "04_task_running.png")

        require(wait_until(app, lambda: any(t["status"] == "completed" for t in window._tasks), 40),
                "任务未完成")
        wait_until(app, lambda: window.progress.value() == 100, 5)
        shot(app, window, "05_task_completed.png")

        # 取消演示：再启动一个任务并取消
        tasks_before = len(window._tasks)
        QTest.mouseClick(window.start_btn, Qt.MouseButton.LeftButton)
        if wait_until(app, lambda: len(window._tasks) == tasks_before + 1, 10):
            window._select_by_id(window.task_list, window._tasks[0]["id"])
            wait_until(app, lambda: window._current_task_id == window._tasks[0]["id"], 5)
            QTest.mouseClick(window.cancel_btn, Qt.MouseButton.LeftButton)
            wait_until(app, lambda: "取消受理" in window.statusBar().currentMessage(), 10)
        shot(app, window, "06_after_cancel.png")
    except StepFail as exc:
        failures.append(str(exc))
        print(f"[demo] FAIL: {exc}", file=sys.stderr)
    finally:
        window.close()
        app.processEvents()
        cleaned = wait_until(app, lambda: manager.all_stopped(), 15)
        print(f"[demo] 清理：子进程全部退出={cleaned}", flush=True)

    if failures:
        print(f"[demo] 结果：失败（{failures[0]}）")
        return 1
    if not cleaned:
        print("[demo] 结果：失败（子进程未全部退出）", file=sys.stderr)
        return 1
    print("[demo] DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
