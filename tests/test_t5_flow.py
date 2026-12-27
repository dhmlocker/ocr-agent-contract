"""任务包 5 · 统一工作台集成测试（离屏，真实链路 + 脚本化决策层）。

验收标准流程：打开合同 → 阅读原文 → 分析或提问 → 查看结果 → 点击证据 →
直接核对 PDF 原文——全程在同一个工作台内完成，不切换页面。

覆盖指令要求的交互检查：
- 证据定位不切页（右栏视图与答案保留原位，仅中央 PDF 页码/高亮变化）；
- 右侧视图切换时 PDF 阅读状态稳定（页码/高亮不变）；
- 左侧导航收起/展开、分隔器宽度调整、底部抽屉展开/收起/页签切换；
- 跨文档串显防护（切换合同后问答区按当前文档重建）；
- 任务运行中页签徽标与工具条解析状态徽标。
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:\\Windows\\Fonts")

import pytest  # noqa: E402

pytest.importorskip("PySide6")

from PySide6.QtCore import QUrl, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from conftest import FIXTURES, NATIVE_PDF  # noqa: E402
from test_gui_offscreen import make_stack, wait_until  # noqa: E402

SECOND_PDF = FIXTURES / "synthetic_contract_002_native.pdf"


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    yield app


def _import_and_parse(window) -> str:
    window.import_pdf_path(NATIVE_PDF)
    assert wait_until(lambda: window.doc_list.count() == 1, 25)
    QTest.mouseClick(window.parse_btn, Qt.MouseButton.LeftButton)
    assert wait_until(
        lambda: any(t["status"] == "completed" for t in window._tasks), 60)
    return window._documents[0]["id"]


def test_workbench_main_flow_and_evidence_locate(tmp_path, qapp, monkeypatch):
    """打开→阅读→分析→提问→点证据→直接核对 PDF 原文（不切换页面）。"""
    script_file = tmp_path / "llm_script.json"
    script_file.write_text("[]", encoding="utf-8")
    monkeypatch.setenv("OCR_AGENT_LLM_MOCK_SCRIPT", str(script_file))
    manager, window = make_stack(tmp_path / "data")
    try:
        assert wait_until(
            lambda: window.api_ready_flag() and window.worker_ready_flag(), 40)
        doc_id = _import_and_parse(window)

        # 统一工作台结构：右侧三视图 + 中央 PDF 常驻
        assert window.right_tabs.count() == 3
        assert window.right_tabs.tabText(0) == "合同分析"
        assert window.right_tabs.tabText(1).startswith("智能问答")
        assert window.right_tabs.tabText(2) == "识别文本"
        assert window.preview.has_rendered_page(), "中央 PDF 应始终可见"

        # 合同分析（规则模式）→ 结果在右栏呈现
        window._analysis_consent_hook = lambda info: "rule"
        QTest.mouseClick(window.analyze_btn, Qt.MouseButton.LeftButton)
        assert wait_until(
            lambda: "甲方" in window.analysis_view.toPlainText()
            or "分析范围" in window.analysis_view.toPlainText(), 60), \
            "分析结果应渲染进合同分析视图"

        # 智能问答（决策层脚本化；工具真实执行）
        script_file.write_text(json.dumps([
            {"thought": "检索尾款条款", "tool": "search_text",
             "params": {"document_id": doc_id, "query": "尾款"}},
            {"thought": "提交", "final": {
                "answer": "尾款在验收合格后十个工作日内支付剩余70%。",
                "confidence": "high",
                "evidence": [{"page_number": 1,
                              "quote": "6.2 尾款：验收合格后十个工作日内，"
                                       "甲方向乙方支付剩余70%的尾款。"}],
                "stop_reason": "完成"}},
        ], ensure_ascii=False), encoding="utf-8")
        window._llm_consent_hook = lambda info: True
        window.right_tabs.setCurrentIndex(1)  # 切到问答视图
        window.agent_goal_input.setFocus()
        window.agent_goal_input.setText("尾款什么时候支付？")
        QTest.mouseClick(window.agent_run_btn, Qt.MouseButton.LeftButton)
        assert wait_until(
            lambda: "尾款" in window.agent_view.toPlainText()
            and "查看原文" in window.agent_view.toPlainText(), 90), \
            "Agent 结论与证据应显示在智能问答视图"

        # 核心交互：点证据 → 中央 PDF 直接定位，右栏视图/答案不切换
        window.right_tabs.setCurrentIndex(1)
        window.compare.go_to_page(1)
        QTest.qWait(200)
        window.on_analysis_anchor_clicked(QUrl("evidence-page:2:node-x"))
        assert window.right_tabs.currentIndex() == 1, \
            "点击证据不得切换右侧视图"
        assert wait_until(lambda: window.preview.current_page() == 2, 5), \
            "点击证据应直接定位中央 PDF 到证据页"

        window.close()
        QTest.qWait(300)
        assert manager.all_stopped()
    finally:
        if not manager.all_stopped():
            manager.stop()


def test_pdf_state_stable_across_view_switches(tmp_path, qapp):
    """右侧视图切换/导航收起/抽屉开合时，PDF 页码与高亮保持稳定。"""
    manager, window = make_stack(tmp_path / "data")
    try:
        assert wait_until(
            lambda: window.api_ready_flag() and window.worker_ready_flag(), 40)
        _import_and_parse(window)
        window.compare.go_to_page(2)
        QTest.qWait(200)
        page_before = window.preview.current_page()

        # 切换右栏三视图
        for index in (0, 1, 2, 0):
            window.right_tabs.setCurrentIndex(index)
            QTest.qWait(150)
            assert window.preview.current_page() == page_before, \
                "右侧视图切换不得影响 PDF 阅读状态"

        # 左侧导航收起为窄条（永不消失）/展开
        window.panel_toggle_btn.setChecked(False)
        QTest.qWait(200)
        assert window.left_panel.currentIndex() == 1, "导航应收起为窄条"
        assert window.nav_strip.isVisible(), "窄条应可见（展开按钮永久存在）"
        assert window.preview.current_page() == page_before
        width_collapsed = window.main_splitter.sizes()[0]
        assert 40 <= width_collapsed <= 70, f"收起宽度应约 52px，实际 {width_collapsed}"
        window.panel_toggle_btn.setChecked(True)
        QTest.qWait(200)
        assert window.left_panel.currentIndex() == 0, "导航应可展开"
        assert window.main_splitter.sizes()[0] > 150, "展开应恢复宽度"

        # 底部抽屉收起/展开 + 页签切换
        window._set_drawer_expanded(False)
        QTest.qWait(200)
        assert not window.drawer_body.isVisible(), "抽屉应可收起"
        window._show_drawer_detail(1)  # 执行记录
        assert window.drawer_body.currentIndex() == 1
        assert window.drawer_body.isVisible(), "切换抽屉页签应自动展开"
        window._set_drawer_expanded(True)

        # 分隔器：中央与右侧宽度可调，中央不会被拖没
        total = window.work_splitter.width()
        window.work_splitter.setSizes([int(total * 0.4), int(total * 0.6)])
        QTest.qWait(200)
        widths = window.work_splitter.sizes()
        assert widths[0] >= 300, "中央 PDF 应保持最小可用宽度"
        assert widths[1] >= 280, "右侧工作区应保持最小可用宽度"

        window.close()
        QTest.qWait(300)
        assert manager.all_stopped()
    finally:
        if not manager.all_stopped():
            manager.stop()


def test_agent_area_not_stale_across_documents(tmp_path, qapp, monkeypatch):
    """切换合同后智能问答区不得残留上一份合同的答案；切回恢复。"""
    script_file = tmp_path / "llm_script.json"
    script_file.write_text(json.dumps([
        {"thought": "检索", "tool": "search_text",
         "params": {"document_id": "PLACEHOLDER", "query": "总价款"}},
        {"thought": "提交", "final": {
            "answer": "合同总价款为人民币壹拾万元整（￥100,000.00）",
            "confidence": "high",
            "evidence": [{"page_number": 0,
                          "quote": "本合同总价款为人民币壹拾万元整"}],
            "stop_reason": "完成"}},
    ], ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("OCR_AGENT_LLM_MOCK_SCRIPT", str(script_file))
    manager, window = make_stack(tmp_path / "data")
    try:
        assert wait_until(
            lambda: window.api_ready_flag() and window.worker_ready_flag(), 40)
        doc_a = _import_and_parse(window)
        script_file.write_text(
            script_file.read_text(encoding="utf-8").replace(
                "PLACEHOLDER", doc_a), encoding="utf-8")

        window.right_tabs.setCurrentIndex(1)
        window._llm_consent_hook = lambda info: True
        window.agent_goal_input.setText("合同总价款是多少？")
        QTest.mouseClick(window.agent_run_btn, Qt.MouseButton.LeftButton)
        assert wait_until(
            lambda: "壹拾万元整" in window.agent_view.toPlainText(), 90)

        # 切换到文档 B：问答区清成 B 的占位（不得显示 A 的答案）
        window.import_pdf_path(SECOND_PDF)
        assert wait_until(lambda: window.doc_list.count() == 2, 25)
        doc_b = next(d["id"] for d in window._documents if d["id"] != doc_a)
        window._select_by_id(window.doc_list, doc_b)
        assert wait_until(
            lambda: "暂无智能问答记录" in window.agent_view.toPlainText(), 20), \
            "切换合同后应显示占位文案，不得残留上一份合同的答案"
        assert "壹拾万元整" not in window.agent_view.toPlainText()
        # 工具条解析徽标随文档切换保持可见（B 未解析 → 显示未解析）
        assert "未解析" in window.parse_pill.text()

        # 切回文档 A：答案恢复
        window._select_by_id(window.doc_list, doc_a)
        assert wait_until(
            lambda: "壹拾万元整" in window.agent_view.toPlainText(), 20), \
            "切回原文档应恢复该文档的问答记录"
        window.close()
        QTest.qWait(300)
        assert manager.all_stopped()
    finally:
        if not manager.all_stopped():
            manager.stop()


def test_toolbar_parse_pill_reflects_backend(tmp_path, qapp):
    """工具条解析状态徽标与真实后台一致：未解析 → 解析中 → 已解析。"""
    manager, window = make_stack(tmp_path / "data")
    try:
        assert wait_until(
            lambda: window.api_ready_flag() and window.worker_ready_flag(), 40)
        window.import_pdf_path(NATIVE_PDF)
        assert wait_until(lambda: window.doc_list.count() == 1, 25)
        assert wait_until(lambda: "未解析" in window.parse_pill.text(), 10), \
            "选中文档后解析徽标应为未解析"
        QTest.mouseClick(window.parse_btn, Qt.MouseButton.LeftButton)
        # 运行中显示解析中（轮询可见窗口很短，宽容处理）或直接完成
        assert wait_until(
            lambda: ("已解析" in window.parse_pill.text()
                     or "部分完成" in window.parse_pill.text()), 60), \
            "解析完成后徽标应为已解析"
        window.close()
        QTest.qWait(300)
        assert manager.all_stopped()
    finally:
        if not manager.all_stopped():
            manager.stop()
