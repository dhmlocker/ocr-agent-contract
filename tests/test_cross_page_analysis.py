"""任务包2 定向修复：合同分析是否覆盖整份文档（用户验收问题二）。

样本：``tests/fixtures/t2_crosspage_analysis.pdf``（3 页原生文字）
- 第 1 页：封面/说明，**不含任何合同要素**；
- 第 2 页：甲乙方 + 合同总价款；
- 第 3 页：履行期限 + 付款比例 + 签署日期。

验证链路：Document IR → 分析任务 → Worker → 字段抽取 → 落库 → GUI 展示。
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pymupdf
import pytest

from conftest import data_env  # noqa: F401 - pytest 夹具
from ocr_agent import config, db
from ocr_agent.analysis.store import get_evidence_for_finding, get_findings, save_field_findings
from ocr_agent.parsing import parse_pdf
from ocr_agent.parsing.runner import load_ir

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

CROSSPAGE_PDF = Path(__file__).resolve().parent / "fixtures" / "t2_crosspage_analysis.pdf"


def _seed(src: Path = CROSSPAGE_PDF, doc_id: str = "doc-crosspage") -> str:
    data = src.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    rel = f"documents/{sha}.pdf"
    target = config.data_dir() / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        page_count = pdf.page_count
    with db.session(config.db_path()) as conn:
        db.insert_document(conn, doc_id=doc_id, sha256=sha,
                           original_name=src.name, storage_rel_path=rel,
                           page_count=page_count, size_bytes=len(data))
    return doc_id


def _ir_nodes(run_id: str) -> list[dict]:
    ir = load_ir(run_id)
    sources = {s.id: s for s in ir.sources}
    return [{**node.model_dump(), "page": sources[node.source_ids[0]].page,
             "precision": sources[node.source_ids[0]].precision}
            for node in ir.nodes]


# ---------------------------------------------------------------- IR 覆盖


def test_all_pages_reach_analysis_input(data_env):  # noqa: F811
    """解析后的 IR 必须包含 3 页全部节点（分析输入不是只有第一页）。"""
    doc_id = _seed()
    run = parse_pdf(doc_id)
    assert run.status == "completed"
    ir = load_ir(run.id)
    assert len(ir.pages) == 3
    nodes = _ir_nodes(run.id)
    pages = {node["page"] for node in nodes}
    assert pages == {0, 1, 2}, "三个页面的节点都应进入分析输入"


# --------------------------------------------------------- 字段抽取范围


def test_fields_come_from_later_pages(data_env):  # noqa: F811
    """第 1 页无要素：所有字段结论必须来自第 2、3 页。"""
    doc_id = _seed()
    run = parse_pdf(doc_id)
    nodes = _ir_nodes(run.id)
    with db.session(config.db_path()) as conn:
        fc, ec = save_field_findings(conn, doc_id, run.id, nodes)
        findings = get_findings(conn, doc_id)
        evidence = {f["field_name"]: get_evidence_for_finding(conn, f["id"])
                    for f in findings}

    assert fc >= 5 and ec >= fc
    fields = {f["field_name"]: f for f in findings}
    assert {"party_a", "party_b", "total_amount_text",
            "performance_period", "sign_date"} <= set(fields)
    assert fields["party_a"]["value"] == "星河测试科技有限公司"
    assert fields["sign_date"]["value"] == "2026年2月10日"

    for finding in findings:
        assert finding["value"], "不得出现空值结论"
        for ev in evidence[finding["field_name"]]:
            assert ev["page_number"] >= 1, \
                f"字段 {finding['field_name']} 的证据不应来自第 1 页"

    # 第 2 页字段（甲乙方/金额）与第 3 页字段（期限/日期）都必须有证据
    pages = {ev["page_number"] for items in evidence.values() for ev in items}
    assert pages >= {1, 2}, f"证据应覆盖第 2、3 页，实际 {pages}"


def test_same_field_on_multiple_pages_kept_as_evidence(data_env):  # noqa: F811
    """同一字段在后续页面重复出现时必须保留为补充证据（不再被丢弃）。"""
    doc_id = _seed()
    run = parse_pdf(doc_id)
    nodes = _ir_nodes(run.id)
    # 追加一条第 3 页的"甲方"同值重复（模拟盖章页再次出现）
    extra = {"id": "n-extra", "type": "paragraph", "order": 999, "parent_id": None,
             "text": "甲方：星河测试科技有限公司（盖章）", "source_ids": ["s-x"],
             "page": 2, "precision": "page_only"}
    with db.session(config.db_path()) as conn:
        save_field_findings(conn, doc_id, run.id, nodes + [extra])
        findings = get_findings(conn, doc_id)
        party_a = next(f for f in findings if f["field_name"] == "party_a")
        evs = get_evidence_for_finding(conn, party_a["id"])
    pages = sorted(ev["page_number"] for ev in evs)
    assert pages == [1, 2], f"甲方应同时保留第 2、3 页证据，实际 {pages}"
    assert party_a["value"] == "星河测试科技有限公司", "值仍取首个匹配，不因佐证改变"


def test_reanalysis_does_not_duplicate_findings(data_env):  # noqa: F811
    """同一次解析运行重复分析不应堆叠重复结论（旧结果显示为"只分析首页"）。"""
    doc_id = _seed()
    run = parse_pdf(doc_id)
    nodes = _ir_nodes(run.id)
    with db.session(config.db_path()) as conn:
        first = save_field_findings(conn, doc_id, run.id, nodes)
        count_after_first = len(get_findings(conn, doc_id))
        second = save_field_findings(conn, doc_id, run.id, nodes)
        count_after_second = len(get_findings(conn, doc_id))
    assert first[0] == second[0]
    assert count_after_first == count_after_second


# ------------------------------------------------- Worker 分析任务范围


def test_worker_analyze_reports_full_document_scope(data_env):  # noqa: F811
    """Worker 分析任务结果必须如实上报覆盖的页数与文本块数。"""
    from ocr_agent.worker.__main__ import _run_analyze_task

    doc_id = _seed()
    run = parse_pdf(doc_id)
    status, result, error = _run_analyze_task(
        {"id": "task-crosspage", "document_ids": [doc_id], "params": None})

    assert status == "completed" and error is None
    assert result["parse_run_id"] == run.id
    assert result["analyzed_pages"] == [0, 1, 2]
    assert result["document_page_count"] == 3
    assert result["analyzed_nodes"] == len(_ir_nodes(run.id))
    assert result["findings_count"] >= 5


# ------------------------------------------------------------- GUI 展示


@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


class _CompareStub:
    def __init__(self, result: dict | None) -> None:
        self._result = result

    def current_result(self) -> dict | None:
        return self._result


def _stub_window(qapp, findings: list[dict], *, run_id: str, scope: dict | None,  # noqa: ARG001
                 current_result: dict | None) -> object:
    """构造只用于渲染的分析页宿主（不启动 API/Worker 子进程）。"""
    from PySide6.QtWidgets import QLabel, QTextBrowser

    from ocr_agent.gui.app import MainWindow

    window = MainWindow.__new__(MainWindow)
    window.analysis_view = QTextBrowser()
    window.agent_view = QTextBrowser()
    window.analysis_detail_view = QTextBrowser()
    window.analysis_state_label = QLabel()
    window._analysis_state = "done"
    window._analysis_scope = scope
    window._analysis_tasks_seen = set()
    window._current_document_id = "doc-crosspage"
    window._tasks = [{"id": "task-1", "type": "analyze", "status": "completed",
                      "document_ids": ["doc-crosspage"],
                      "result": {"type": "analyze", "parse_run_id": run_id,
                                 **(scope or {})}}]
    window.compare = _CompareStub(current_result)
    return window


def test_gui_shows_cross_page_findings(qapp):  # noqa: ARG001
    """GUI 合同分析页：显示分析范围（全部 3 页）与跨页证据（第 2、3 页）。"""
    from ocr_agent.gui.app import MainWindow

    findings = [
        {"kind": "field", "field_name": "party_a", "value": "星河测试科技有限公司",
         "semantic_status": "supported", "parse_run_id": "pr-a",
         "evidence_records": [{"page_number": 1, "quote": "甲方（委托方）：星河测试科技有限公司",
                               "source_ids": ["n-1"]}]},
        {"kind": "field", "field_name": "sign_date", "value": "2026年2月10日",
         "semantic_status": "supported", "parse_run_id": "pr-a",
         "evidence_records": [{"page_number": 2, "quote": "签署日期：2026年2月10日",
                               "source_ids": ["n-2"]}]},
    ]
    scope = {"analyzed_pages": [0, 1, 2], "analyzed_nodes": 12,
             "document_page_count": 3}
    window = _stub_window(qapp, findings, run_id="pr-a", scope=scope,
                          current_result={"parse_run_id": "pr-a"})
    MainWindow._display_findings(window, {"findings": findings})

    html = window.analysis_view.toHtml()
    text = window.analysis_view.toPlainText()
    assert "分析范围" not in text and "12 个文本块" not in text, \
        "覆盖率等技术统计不进合同分析正文"
    assert "第 2 页" in text and "第 3 页" in text, "跨页证据页码必须显示"
    assert "星河测试科技有限公司" in text and "2026年2月10日" in text
    assert "evidence-page:2:n-1" in html, "第 2 页证据应可跳转原文"
    MainWindow._write_analysis_advanced(
        window, {"mode": "rule_only", "analyzer": "rule-engine",
                 "coverage_json": {}, "usage_json": {}, "warnings_json": []},
        findings)
    advanced = window.analysis_detail_view.toPlainText()
    assert "全部 3 页" in advanced and "12 个文本块" in advanced


def test_gui_hides_findings_from_older_parse_runs(qapp):  # noqa: ARG001
    """旧解析运行的字段结论不得混入当前分析页（避免"只分析首页"的过期结果）。"""
    from ocr_agent.gui.app import MainWindow

    findings = [
        {"kind": "field", "field_name": "party_a", "value": "旧运行甲方",
         "semantic_status": "supported", "parse_run_id": "pr-old",
         "evidence_records": [{"page_number": 0, "quote": "旧证据",
                               "source_ids": ["n-old"]}]},
        {"kind": "field", "field_name": "party_b", "value": "新运行乙方",
         "semantic_status": "supported", "parse_run_id": "pr-new",
         "evidence_records": [{"page_number": 1, "quote": "乙方（受托方）：新运行乙方",
                               "source_ids": ["n-new"]}]},
    ]
    window = _stub_window(qapp, findings, run_id="pr-new",
                          scope={"analyzed_pages": [0, 1], "analyzed_nodes": 6,
                                 "document_page_count": 2},
                          current_result={"parse_run_id": "pr-new"})
    MainWindow._display_findings(window, {"findings": findings})

    text = window.analysis_view.toPlainText()
    assert "新运行乙方" in text
    assert "旧运行甲方" not in text, "旧运行结论不应显示"
    assert "另有 1 条来自更早解析运行的旧结论未显示" in text, "应如实说明隐藏了旧结论"
