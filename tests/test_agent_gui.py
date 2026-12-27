"""阶段 4 GUI 离屏测试：Agent 任务在桌面工作台的完整流程（真实工具链路）。"""

from __future__ import annotations

import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from conftest import NATIVE_PDF  # noqa: E402
from test_gui_offscreen import make_stack, wait_until  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    yield app


def test_gui_agent_flow(tmp_path, qapp, monkeypatch):
    """输入目标 → 运行 Agent → 时间线展示真实工具步骤与最终答案 →
    答案落库为"智能助手" finding 出现在分析结果区。"""
    script_file = tmp_path / "llm_script.json"
    script_file.write_text(json.dumps([
        {"thought": "先确认文档状态", "tool": "get_document_info",
         "params": {"document_id": "PLACEHOLDER"}},
        {"thought": "检索总价款条款", "tool": "search_text",
         "params": {"document_id": "PLACEHOLDER", "query": "总价款"}},
        {"thought": "证据充分", "final": {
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
        window.import_pdf_path(NATIVE_PDF)
        assert wait_until(lambda: window.doc_list.count() == 1, 25)
        # 用真实 doc id 重写决策脚本（worker 在 Agent 任务执行时才读取文件）
        doc_id = window._documents[0]["id"]
        script_file.write_text(json.dumps([
            {"thought": "先确认文档状态", "tool": "get_document_info",
             "params": {"document_id": doc_id}},
            {"thought": "检索总价款条款", "tool": "search_text",
             "params": {"document_id": doc_id, "query": "总价款"}},
            {"thought": "证据充分", "final": {
                "answer": "合同总价款为人民币壹拾万元整（￥100,000.00）",
                "confidence": "high",
                "evidence": [{"page_number": 0,
                              "quote": "本合同总价款为人民币壹拾万元整"}],
                "stop_reason": "完成"}},
        ], ensure_ascii=False), encoding="utf-8")
        # 本地解析（真实），使检索命中
        QTest.mouseClick(window.parse_btn, Qt.MouseButton.LeftButton)
        assert wait_until(
            lambda: any(t["status"] == "completed" for t in window._tasks), 60)
        # 选中文档后，所有分析入口按钮必须可用（回归：内联按钮卡死禁用）
        assert window.analyze_btn.isEnabled()
        assert window.analysis_start_btn.isEnabled()
        assert window.agent_run_btn.isEnabled()

        # 运行 Agent（决策层脚本化；工具真实执行；LLM 外发授权注入同意）
        window._llm_consent_hook = lambda info: True
        window.agent_goal_input.setText("合同总价款是多少？给出依据。")
        QTest.mouseClick(window.agent_run_btn, Qt.MouseButton.LeftButton)
        assert wait_until(
            lambda: "壹拾万元整" in window.agent_view.toPlainText(), 90), \
            "Agent 结论应展示在智能助手区"
        agent_view_text = window.agent_view.toPlainText()
        # 普通界面不显示执行过程/工具名/JSON
        assert "get_document_info" not in agent_view_text, \
            "普通视图不得出现内部工具名"
        assert "执行过程" not in agent_view_text
        # 原始多轮记录保留在高级详情
        window.advanced_toggle_btn.setChecked(True)
        assert "get_document_info" in window.agent_raw_view.toPlainText()
        assert "search_text" in window.agent_raw_view.toPlainText()
        # 答案落库为 agent finding；分析结果区只展示字段（Agent 结论不混入）
        # 本测试未执行 analyze，字段区保持空态提示
        assert "尚未执行合同分析" in window.analysis_view.toPlainText()
        assert "壹拾万元整" not in window.analysis_view.toPlainText(), \
            "Agent 结论不得混入字段结果区"
        # 高级详情中保留执行记录（轮次进度事件）
        assert "Agent 第" in window.events_view.toPlainText()

        # 任务包4：证据经程序校验回绑真实节点——「查看原文」链接必须携带
        # node_id（可块级高亮），不得出现空 node_id 的链接
        html = window.agent_view.toHtml()
        assert "evidence-page:1:" in html, "答案应带证据原文链接"
        assert 'evidence-page:1:"' not in html and \
               "evidence-page:1:<" not in html, \
            "证据链接不得为空 node_id（应回绑真实节点）"
        assert "证据校验" in window.agent_view.toPlainText(), \
            "应显示证据校验摘要（N/M 条通过原文核验）"

        window.close()
        QTest.qWait(300)
        assert manager.all_stopped()
    finally:
        if not manager.all_stopped():
            manager.stop()


def test_gui_agent_shows_failure_reason(tmp_path, qapp, monkeypatch):
    """模型调用失败（如凭据被拒）时，智能助手区必须如实显示原因——
    绝不允许停留在"Agent 任务创建中"占位文案上（任务包4 真实使用反馈）。"""
    # 不可达端点：Worker 内 LLM 请求立即失败，零真实网络请求
    monkeypatch.setenv("OCR_AGENT_LLM_BASE_URL", "http://127.0.0.1:9")
    manager, window = make_stack(tmp_path / "data")
    try:
        assert wait_until(
            lambda: window.api_ready_flag() and window.worker_ready_flag(), 40)
        window.import_pdf_path(NATIVE_PDF)
        assert wait_until(lambda: window.doc_list.count() == 1, 25)
        QTest.mouseClick(window.parse_btn, Qt.MouseButton.LeftButton)
        assert wait_until(
            lambda: any(t["status"] == "completed" for t in window._tasks), 60)

        window._llm_consent_hook = lambda info: True
        window.agent_goal_input.setText("合同总价款是多少？")
        QTest.mouseClick(window.agent_run_btn, Qt.MouseButton.LeftButton)
        assert wait_until(
            lambda: any(t["type"] == "agent" and t["status"] == "failed"
                        for t in window._tasks), 60), "Agent 任务应快速失败"
        QTest.qWait(2000)  # 等自动选中与详情刷新链路完成
        text = window.agent_view.toPlainText()
        assert "任务创建中" not in text, "失败后不得停留在创建占位文案"
        assert ("未能完成" in text) or ("LLM" in text), \
            f"应显示真实失败原因，实际：{text[:120]}"

        # 回归分支一：失败但无 result 载荷（引擎前置校验失败）也要显示原因
        window._current_task_id = "task-simulated-noresult"
        window._update_detail({
            "id": "task-simulated-noresult", "type": "agent",
            "status": "failed", "result": None,
            "stop_reason": "LLM 外发授权无效", "document_ids": [],
            "progress": 13.5, "progress_detail": ""})
        assert "未能完成：LLM 外发授权无效" in window.agent_view.toPlainText()

        # 回归分支二：任务创建请求本身失败也要写入智能助手区
        window.on_action_failed("agent_task", "HTTP 422: 授权校验失败")
        assert "任务未能创建" in window.agent_view.toPlainText()

        window.close()
        QTest.qWait(300)
        assert manager.all_stopped()
    finally:
        if not manager.all_stopped():
            manager.stop()


def test_gui_agent_requires_goal_and_document(tmp_path, qapp):
    """无文档/无目标时给出明确错误反馈，不创建任务。"""
    manager, window = make_stack(tmp_path / "data")
    try:
        assert wait_until(lambda: window.api_ready_flag(), 40)
        # 无文档时点击
        QTest.mouseClick(window.agent_run_btn, Qt.MouseButton.LeftButton)
        assert wait_until(lambda: bool(window.error_text()), 10), \
            "未选文档运行 Agent 应出现错误横幅"
        window.close()
        QTest.qWait(300)
        assert manager.all_stopped()
    finally:
        if not manager.all_stopped():
            manager.stop()
