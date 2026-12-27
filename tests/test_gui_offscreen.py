"""阶段 1 GUI 离屏端到端测试：真实 QProcess 子进程 + 真实窗口事件循环。

说明：PySide6 6.12 wheel 不含 QtPdf，预览控件使用 pypdfium2 渲染（见
src/ocr_agent/gui/pdf_preview.py 头注）。本文件在 offscreen 平台运行，
验证导入/预览/任务/关闭无孤儿进程/重启可查等场景。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from conftest import NATIVE_PDF
from ocr_agent.gui.app import MainWindow
from ocr_agent.gui.process_manager import ProcessManager


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def wait_until(predicate, timeout_s: float, step_ms: int = 100) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        QTest.qWait(step_ms)
    return False


def make_stack(data_dir: Path, *, start_worker: bool = True):
    from PySide6.QtCore import QSettings

    settings = QSettings(str(Path(data_dir) / "gui.ini"), QSettings.Format.IniFormat)
    manager = ProcessManager(data_dir=Path(data_dir), start_api=True,
                             start_worker=start_worker)
    manager.start()
    window = MainWindow(manager, settings=settings)
    window.show()
    return manager, window


def test_gui_import_task_flow(tmp_path, qapp):
    manager, window = make_stack(tmp_path / "data")
    try:
        assert wait_until(lambda: window.api_ready_flag() and window.worker_ready_flag(), 40), \
            "API/Worker 未在超时内就绪"

        # 导入合成原生 PDF → 列表出现 → 预览渲染
        window.import_pdf_path(NATIVE_PDF)
        assert wait_until(lambda: window.doc_list.count() == 1, 25), "导入后文档列表应有 1 条"
        assert wait_until(lambda: window.preview.has_rendered_page(), 25), "预览应渲染出页面"
        assert window.preview.page_count() == 2

        # 缩放与翻页
        base_width = window.preview.image_label.pixmap().width()
        window.preview.set_zoom(1.5)
        assert wait_until(
            lambda: abs(window.preview.image_label.pixmap().width() - base_width) > 5, 10
        ), "缩放后位图宽度应变化"
        window.preview.page_spin.setValue(2)
        assert wait_until(lambda: window.preview.current_page() == 2, 5)

        # 创建模拟任务（任务包5：开发用按钮已从界面移除，经 API 直接创建）
        window.client.create_task([], task_type="mock")
        assert wait_until(lambda: window.task_list.count() == 1, 15), "任务应出现在列表"
        assert wait_until(lambda: any(t["status"] == "running" for t in window._tasks), 30)
        ticks_before = window.ui_ticks()
        assert wait_until(lambda: any(t["status"] == "completed" for t in window._tasks), 60)
        assert window.ui_ticks() - ticks_before >= 5, "任务运行期间 UI 心跳计数应增长（窗口未冻结）"

        # 再创建一个任务并取消（排队/运行中取消 → cancelled；已完成任务不提供取消）
        window.client.create_task([], task_type="mock")
        assert wait_until(lambda: len(window._tasks) == 2, 15)
        second_task = window._tasks[0]  # 列表按创建时间降序，最新为可取消任务
        window._select_by_id(window.task_list, second_task["id"])
        assert wait_until(lambda: window.cancel_btn.isEnabled(), 10)
        QTest.mouseClick(window.cancel_btn, Qt.MouseButton.LeftButton)
        assert wait_until(
            lambda: "受理取消" in window.statusBar().currentMessage(), 10)
        assert wait_until(
            lambda: any(t["status"] == "cancelled" for t in window._tasks), 25
        ), "取消后任务应变为 cancelled"
        completed_task = next(t for t in window._tasks if t["status"] == "completed")
        window._select_by_id(window.task_list, completed_task["id"])
        assert wait_until(lambda: not window.cancel_btn.isEnabled(), 10), \
            "已完成任务上取消按钮应禁用"

        # 关闭窗口 → 子进程全部退出，无孤儿
        window.close()
        QTest.qWait(300)
        assert manager.all_stopped(), "关闭窗口后 API/Worker 子进程应全部退出"
        # 回归（停止信号路径一致性）：Worker 应收到停止信号优雅退出（退出码 0），而非被强杀
        assert manager.worker_process is not None and manager.worker_process.exitCode() == 0, \
            f"Worker 退出码={manager.worker_process.exitCode()}（应为 0，表示收到停止信号正常退出）"
        assert manager.api_process is not None and manager.api_process.exitCode() == 0, \
            f"API 退出码={manager.api_process.exitCode()}（应为 0，表示经 /shutdown 正常关闭）"
    finally:
        if not manager.all_stopped():
            manager.stop()


def test_gui_close_reopen_preserves_records(tmp_path, qapp):
    data_dir = tmp_path / "data"
    manager1, window1 = make_stack(data_dir)
    try:
        assert wait_until(lambda: window1.api_ready_flag() and window1.worker_ready_flag(), 40)
        window1.import_pdf_path(NATIVE_PDF)
        assert wait_until(lambda: window1.doc_list.count() == 1, 25)
        window1.client.create_task([], task_type="mock")
        assert wait_until(lambda: any(t["status"] == "completed" for t in window1._tasks), 60)
        # 再创建一个任务，在运行中强杀 Worker（模拟中断）
        window1.client.create_task([], task_type="mock")
        assert wait_until(lambda: len(window1._tasks) == 2, 15)
        assert wait_until(lambda: any(t["status"] == "running" for t in window1._tasks), 30)
        assert manager1.worker_process is not None
        manager1.worker_process.kill()
        window1.close()
        QTest.qWait(300)
        assert manager1.all_stopped()
    finally:
        if not manager1.all_stopped():
            manager1.stop()

    # 重开（新端口/新令牌，同一数据目录）：记录仍可查看，中断任务不伪称成功
    manager2, window2 = make_stack(data_dir)
    try:
        assert wait_until(lambda: window2.api_ready_flag() and window2.worker_ready_flag(), 40)
        assert wait_until(lambda: window2.doc_list.count() == 1, 25), "重启后文档记录仍可见"
        assert wait_until(
            lambda: len(window2._tasks) == 2
            and any(t["status"] == "completed" for t in window2._tasks)
            and any(t["status"] == "failed" for t in window2._tasks),
            45,
        ), "已完成任务保持 completed；被中断任务由新 Worker 启动检查标记为 failed"
        # tasks 列表按 created_at 降序 → 第一个是被中断的任务；选中查看原因
        interrupted = next(t for t in window2._tasks if t["status"] == "failed")
        window2._select_by_id(window2.task_list, interrupted["id"])
        assert wait_until(lambda: "中断" in window2.task_reason_label.text(), 20), \
            "详情面板应显示中断原因"
        window2.close()
        QTest.qWait(300)
        assert manager2.all_stopped()
    finally:
        if not manager2.all_stopped():
            manager2.stop()


def test_gui_parse_task_cloud(tmp_path, qapp, monkeypatch):
    """云端解析全流程（模拟响应）：引擎选择→授权（注入同意）→任务完成→结果展示。"""
    mock_file = tmp_path / "mock.json"
    mock_body = "\n".join(
        f"第{i}段：这是用于撑长识别结果的正文字符串，包含中文与 English words。"
        for i in range(60))
    mock_file.write_text(json.dumps({
        "content": "<|grounding|>合成测试合同（SYN-C-001）\n甲方：测试甲。\n" + mock_body
    }), encoding="utf-8")
    monkeypatch.setenv("OCR_AGENT_DEEPSEEK_MOCK_RESPONSE", str(mock_file))

    manager, window = make_stack(tmp_path / "data")
    try:
        assert wait_until(lambda: window.api_ready_flag() and window.worker_ready_flag(), 40)
        window.import_pdf_path(NATIVE_PDF)
        assert wait_until(lambda: window.doc_list.count() == 1, 25)
        assert wait_until(lambda: window.preview.has_rendered_page(), 25)

        window.engine_combo.setCurrentIndex(1)  # DeepSeek-OCR 云端
        window._cloud_consent_hook = lambda info: True  # 模拟用户点击“同意”
        QTest.mouseClick(window.parse_btn, Qt.MouseButton.LeftButton)
        assert wait_until(lambda: window.task_list.count() == 1, 15), "解析任务应出现在列表"
        assert wait_until(
            lambda: any(t["status"] == "completed" for t in window._tasks), 60)
        # 回归（页签自动跳回 bug）：解析完成后，后台任务刷新不得自动切换视图
        assert wait_until(
            lambda: "解析" in window.result_view.toPlainText() and "页有文字" in window.result_view.toPlainText(), 10)
        index_before = window.right_tabs.currentIndex()
        QTest.qWait(2500)  # 跨越多个轮询周期
        assert window.right_tabs.currentIndex() == index_before, \
            "后台任务状态刷新不得自动切换右侧视图"
        # 统一工作台：PDF 始终可见；选择解析任务后识别文本应展示当前页内容
        parse_task = next(t for t in window._tasks
                          if (t.get("result") or {}).get("type") == "parse")
        window._select_by_id(window.task_list, parse_task["id"])
        assert wait_until(
            lambda: "第 1 页" in window.compare.ocr_view.toPlainText(), 10), \
            "识别文本视图应展示当前页识别内容"
        assert "<|" not in window.compare.ocr_view.toPlainText(), "不应有标记残留"
        assert "甲方：测试甲。" in window.compare.ocr_view.toPlainText()
        # 页码同步：切到第 2 页 → 识别文本视图同步
        window.compare.go_to_page(2)
        assert wait_until(
            lambda: "第 2 页" in window.compare.ocr_view.toPlainText(), 5), \
            "切换 PDF 页后识别结果应同步到对应页"
        # 用户切到「识别文本」视图阅读（滚动保持语义以真实阅读路径验证）
        window.right_tabs.setCurrentIndex(2)
        QTest.qWait(300)
        compare_bar = window.compare.ocr_view.verticalScrollBar()
        compare_bar.setValue(5)
        QTest.qWait(2000)  # 跨越多个轮询周期
        assert window.compare.ocr_view.verticalScrollBar().value() == 5, \
            "阅读过程中滚动位置不应被轮询重置"
        # 用户手动切到合同分析视图 → 轮询期间不得被跳回
        window.right_tabs.setCurrentIndex(1)
        QTest.qWait(2500)
        assert window.right_tabs.currentIndex() == 1, \
            "手动切换后的右侧视图不得被轮询覆盖"
        # 高级详情保留解析运行信息（底部抽屉「解析摘要」页）
        assert "解析" in window.result_view.toPlainText()

        window.close()
        QTest.qWait(300)
        assert manager.all_stopped()
    finally:
        if not manager.all_stopped():
            manager.stop()


def test_gui_analysis_export_flow(tmp_path, qapp):
    """任务包5 整改后主流程（离屏回归）：解析→分析概览→证据整条定位→导出落盘。

    检索侧栏已按整改指令从识别文本视图移除（FTS 能力保留在 API/Agent 工具层）。
    """
    manager, window = make_stack(tmp_path / "data")
    try:
        assert wait_until(lambda: window.api_ready_flag() and window.worker_ready_flag(), 40)
        window.import_pdf_path(NATIVE_PDF)
        assert wait_until(lambda: window.doc_list.count() == 1, 25)
        assert wait_until(lambda: window.preview.has_rendered_page(), 25)

        # 本地解析（PyMuPDF，无云端、无授权弹窗；解析入口在识别文本视图顶部）
        window.right_tabs.setCurrentIndex(2)
        QTest.mouseClick(window.parse_btn, Qt.MouseButton.LeftButton)
        assert wait_until(lambda: window.task_list.count() == 1, 15)
        assert wait_until(
            lambda: any(t["status"] == "completed" for t in window._tasks), 60)
        parse_task = next(t for t in window._tasks
                          if (t.get("result") or {}).get("type") == "parse")
        window._select_by_id(window.task_list, parse_task["id"])
        assert wait_until(
            lambda: "第 1 页" in window.compare.ocr_view.toPlainText(), 10)

        # 视图停留稳定性：切到合同概览，跨多个轮询周期不得被跳回
        window.right_tabs.setCurrentIndex(1)
        QTest.qWait(2500)
        assert window.right_tabs.currentIndex() == 1, \
            "合同概览视图不得被后台刷新自动跳回"

        # 合同分析：开始分析 → 业务化概览（无技术状态噪声）
        window._analysis_consent_hook = lambda info: "rule"
        QTest.qWait(300)
        QTest.mouseClick(window.analyze_btn, Qt.MouseButton.LeftButton)
        assert wait_until(
            lambda: "甲方" in window.analysis_view.toPlainText(), 60), \
            "分析完成后合同概览应展示字段结果"
        analysis_text = window.analysis_view.toPlainText()
        assert "基础信息" in analysis_text, "语义结果应按类别分组展示"
        # 任务包5：正文无技术校验说明与状态噪声
        assert "依据模糊" not in analysis_text
        assert "未通过程序校验" not in analysis_text
        assert "start_date" not in analysis_text

        # 证据整条可点击定位：概览条目携带 evidence-page 锚点
        assert wait_until(
            lambda: "evidence-page:" in window.analysis_view.toHtml(), 10), \
            "分析条目应整条可点击定位 PDF"

        # 导出：注入保存路径 → JSON 与 Markdown 均真实落盘
        window._export_path_hook = lambda default: str(tmp_path / default)
        QTest.mouseClick(window.export_json_btn, Qt.MouseButton.LeftButton)
        exported_json = tmp_path / f"analysis_{window._current_document_id}.json"
        assert wait_until(lambda: exported_json.exists(), 15), "导出 JSON 应写文件"
        data = json.loads(exported_json.read_text(encoding="utf-8"))
        assert data.get("findings"), "导出 JSON 应包含 findings"
        QTest.mouseClick(window.export_md_btn, Qt.MouseButton.LeftButton)
        exported_md = tmp_path / f"analysis_{window._current_document_id}.md"
        assert wait_until(lambda: exported_md.exists(), 15), "导出 MD 应写文件"
        assert "合同分析报告" in exported_md.read_text(encoding="utf-8")

        window.close()
        QTest.qWait(300)
        assert manager.all_stopped()
    finally:
        if not manager.all_stopped():
            manager.stop()


def test_gui_startup_maximized(tmp_path, qapp):
    """应用启动默认最大化（用户明确要求，不再依赖上次窗口记忆）。"""
    manager = ProcessManager(data_dir=tmp_path / "d1")
    manager.start()
    window = MainWindow(manager)
    window.show()
    try:
        assert wait_until(lambda: window.api_ready_flag(), 40)
        assert window.isMaximized(), "启动应默认最大化"
        window.close()
        QTest.qWait(300)
        assert manager.all_stopped()
    finally:
        if not manager.all_stopped():
            manager.stop()


def test_gui_api_kill_shows_error(tmp_path, qapp):
    manager, window = make_stack(tmp_path / "data", start_worker=False)
    try:
        assert wait_until(lambda: window.api_ready_flag(), 40)
        assert manager.api_process is not None
        manager.api_process.kill()
        assert wait_until(lambda: bool(window.error_text()), 20), \
            "API 被终止后界面应出现明确错误提示"
        assert wait_until(lambda: not window.api_ready_flag(), 25), \
            "健康轮询应显示 API 未就绪"
        window.close()
        QTest.qWait(300)
        assert manager.all_stopped()
    finally:
        if not manager.all_stopped():
            manager.stop()
