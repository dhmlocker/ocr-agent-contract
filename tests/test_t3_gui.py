"""任务包3 · T3-05：合同分析页展示与授权参数（离屏，不启动子进程、零网络）。"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QLabel, QTextBrowser  # noqa: E402

from ocr_agent.gui.rendering import (  # noqa: E402
    analysis_block_html,
    semantic_item_html,
)


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def _finding(key: str, value: str | None, status: str, category: str,
             *, role: str | None = None, display: str = "",
             structured: dict | None = None, notes: list[str] | None = None,
             evidence: list[dict] | None = None, parse_run_id: str = "pr-1") -> dict:
    return {
        "kind": "field", "field_name": key, "value": value,
        "semantic_status": status, "parse_run_id": parse_run_id,
        "payload": {"key": key, "category": category, "display_name": display or key,
                    "role_label": role, "value": value,
                    "structured": structured or {}, "status": status,
                    "notes": notes or [], "source": "llm"},
        "evidence_records": evidence or [],
    }


class _CompareStub:
    def __init__(self, result: dict | None) -> None:
        self._result = result

    def current_result(self) -> dict | None:
        return self._result


def _stub_window(qapp, findings: list[dict], *, analysis_run: dict | None = None,
                 current_result: dict | None = None):  # noqa: ARG001
    from ocr_agent.gui.app import MainWindow

    window = MainWindow.__new__(MainWindow)
    window.analysis_view = QTextBrowser()
    window.agent_view = QTextBrowser()
    window.result_view = QTextBrowser()
    window.analysis_detail_view = QTextBrowser()
    window.analysis_state_label = QLabel()
    window._analysis_state = "done"
    window._analysis_scope = None
    window._analysis_run_summary = None
    window._analysis_tasks_seen = set()
    window._current_document_id = "doc-1"
    window._documents = [{"id": "doc-1", "original_name": "测试合同.pdf"}]
    window._tasks = [{"id": "t1", "type": "analyze", "status": "completed",
                      "document_ids": ["doc-1"],
                      "result": {"type": "analyze", "parse_run_id": "pr-1"}}]
    window.compare = _CompareStub(current_result if current_result is not None
                                  else {"parse_run_id": "pr-1"})
    return window


def test_semantic_item_renders_status_and_structured_details():
    finding = _finding(
        "payment:1", "30%", "supported", "payment", display="预付款",
        structured={"ratio": "30%", "condition": "合同签订后",
                    "deadline": "五个工作日内",
                    "amount": {"text": "30,000.00", "currency": "CNY",
                               "tax_included": True}},
        evidence=[{"page_number": 2, "quote": "合同签订后支付 30%",
                   "source_ids": ["n-0007"]}])
    html = semantic_item_html(finding)
    assert "预付款" in html and "30%" in html
    # 任务包5：整条可点击定位，正文无状态标签/技术说明
    assert "evidence-page:3:n-0007" in html
    # 紧凑格式：条件/时限内联成一行短信息
    assert "合同签订后" in html and "五个工作日内" in html
    assert "evidence-page:3:n-0007" in html, "证据应可跳转原文（1 起页码）"
    assert "金额口径" not in html, "不再展示冗长的结构化明细"


def test_conflicting_and_missing_values_are_honest():
    conflict = _finding("amount:contract", None, "conflicting", "basic",
                        display="合同价款",
                        notes=["同一要素存在冲突的多个取值，需人工确认（不擅自选值）"])
    html = semantic_item_html(conflict)
    assert "存在冲突" in html
    assert "无法确认" in html, "冲突时不显示单一确定值（任务包5 业务化语义）"
    assert "需人工确认" not in html, "技术说明不进正文（进高级详情）"
    assert "notes" not in html

    missing = _finding("party:承包人", None, "not_found", "basic",
                       display="承包人", role="承包人")
    html_missing = semantic_item_html(missing)
    assert "未找到" in html_missing, "not_found 简短状态如实展示"
    assert "未找到依据" not in html_missing, "技术语义标签不进正文"


def test_analysis_block_groups_and_reports_mode():
    findings = [
        _finding("party:发包人", "某某建设中心", "supported", "basic",
                 display="发包人", role="发包人"),
        _finding("payment:1", "20%", "supported", "payment", display="预付款"),
        _finding("clause:验收", "按国家标准验收", "ambiguous", "clause",
                 display="验收标准", notes=["依据不足"]),
        {"kind": "field", "field_name": "sign_date", "value": "2026年1月1日",
         "semantic_status": "supported", "parse_run_id": "pr-1",
         "payload": None, "evidence_records": []},
    ]
    analysis_run = {
        "mode": "llm", "analyzer": "deepseek-ai/DeepSeek-V3",
        "coverage_json": {"pages_total": 44, "pages_with_candidates": list(range(30)),
                          "nodes_in_candidates": 400, "nodes_total": 673,
                          "gaps": ["主题「付款安排」因预算截断，丢弃 2 个候选节点"]},
        "usage_json": {"calls": 4, "total_tokens": 8123},
        "warnings_json": ["检测到文档中的指令性文字（按数据处理，未执行任何指令）"],
    }
    html = analysis_block_html(findings, analysis_run, verbose=True)
    text = html
    assert "分析方式：规则 + 大模型语义抽取" in text
    assert "覆盖 30/44 页" in text and "400/673 个文本块" in text
    assert "模型调用 4 次" in text and "8123 tokens" in text
    assert "覆盖提示" in text and "指令性文字" in text
    assert "基础信息" in text and "付款安排" in text and "条款语义" in text
    assert "其他字段" in text, "旧记录（无 payload）仍要能展示"


def test_payment_table_rendered_in_analysis_page(qapp):  # noqa: ARG001
    from ocr_agent.gui.rendering import payment_table_html

    findings = [
        _finding("payment:1", "20%", "supported", "payment",
                 display="预付款", structured={"ratio": "20%",
                                               "condition": "开工前"},
                 evidence=[{"page_number": 1, "quote": "预付款 20%",
                            "source_ids": ["n-1"]}]),
        _finding("payment:2", "97%", "supported", "payment",
                 display="进度款", structured={"ratio": "97%",
                                               "condition": "竣工验收合格后"},
                 evidence=[{"page_number": 2, "quote": "支付至 97%",
                            "source_ids": ["n-2"]}]),
    ]
    table = payment_table_html(findings)
    assert "<table" in table
    assert "期次" in table and "支付条件" in table and "依据" in table
    assert "预付款" in table and "97%" in table
    assert "预付款" in table
    block = analysis_block_html(findings, None)
    assert "<table" in block and "预付款" in block
    assert "预付款</b>" not in block, "付款只给表，不重复明细卡片"


def test_display_findings_uses_payload_and_analysis_run(qapp):  # noqa: ARG001
    from ocr_agent.gui.app import MainWindow

    findings = [_finding("party:发包人", "某某建设中心", "supported",
                         "basic", display="发包人", role="发包人",
                         evidence=[{"page_number": 0, "quote": "发包人：某某建设中心",
                                    "source_ids": ["n-1"]}])]
    analysis_run = {"mode": "rule_only", "analyzer": "rule-engine",
                    "coverage_json": {"pages_total": 3,
                                      "pages_with_candidates": [0, 1, 2],
                                      "nodes_in_candidates": 9, "nodes_total": 9},
                    "usage_json": {}, "warnings_json": []}
    window = _stub_window(qapp, findings, analysis_run=analysis_run)
    MainWindow._display_findings(window, {"findings": findings,
                                          "analysis_run": analysis_run})
    text = window.analysis_view.toPlainText()
    # 主界面只放结论；模型/覆盖/用时等技术信息在"高级详情"
    assert "发包人" in text and "某某建设中心" in text
    # 任务包5：正文不再有技术状态标签与校验说明（业务内容纯净）
    assert "依据模糊" not in text and "原文支持" not in text
    assert "start_date" not in text
    assert "模型调用" not in text and "分析方式" not in text
    advanced = window.analysis_detail_view.toPlainText()
    assert "高级详情" in advanced and "规则抽取" in advanced and "覆盖" in advanced


def test_analysis_task_params_consent_choices(qapp):  # noqa: ARG001
    from ocr_agent.gui.app import MainWindow

    window = _stub_window(qapp, [])

    window._analysis_consent_hook = lambda info: "rule"
    params = MainWindow._analysis_task_params(window)
    assert params == {"analyze_engine": "rule", "analyze_profile": "quick"}

    captured = {}

    def _hook(info):
        captured.update(info)
        return "llm"

    window._analysis_consent_hook = _hook
    params = MainWindow._analysis_task_params(window)
    assert params["analyze_engine"] == "llm"
    assert params["analyze_profile"] == "full", "深度分析才调用大模型（六主题）"
    consent = params["analysis_llm_consent"]
    assert consent["granted"] is True
    assert consent["document_id"] == "doc-1"
    assert consent["parse_run_id"] == "pr-1"
    assert consent["max_calls"] >= 1
    assert captured["provider"] and captured["model"]
    assert "调用上限" not in captured  # 展示文案由对话框组织

    window._analysis_consent_hook = lambda info: "full"
    params = MainWindow._analysis_task_params(window)
    assert params["analyze_profile"] == "full"

    window._analysis_consent_hook = lambda info: None
    assert MainWindow._analysis_task_params(window) is None, "取消时不得创建任务"


def test_analysis_task_params_without_parse_result(qapp):  # noqa: ARG001
    from ocr_agent.gui.app import MainWindow

    window = _stub_window(qapp, [], current_result={})
    params = MainWindow._analysis_task_params(window)
    assert params == {"analyze_engine": "rule", "analyze_profile": "quick"}, \
        "无解析结果时不做授权询问，交给后台如实报错"
