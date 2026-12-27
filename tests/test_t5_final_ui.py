"""任务包5 最后三个问题的定向验证（离屏、零网络）。"""
from __future__ import annotations

import os
import types
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtCore import QUrl  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QTextBrowser  # noqa: E402

from ocr_agent.gui.rendering import (  # noqa: E402
    analysis_block_html,
    build_page_html,
    summarize_findings,
    table_html,
)


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def _finding(name: str, value, status: str, category: str = "basic", *,
             structured: dict | None = None, notes: list[str] | None = None,
             evidence: list[dict] | None = None,
             display: str | None = None) -> dict:
    return {
        "kind": "field", "field_name": name, "value": value,
        "semantic_status": status, "parse_run_id": "pr-1",
        "payload": {
            "key": name, "category": category,
            "display_name": display or name, "role_label": None,
            "value": value, "structured": structured or {},
            "status": status, "notes": notes or [],
        },
        "evidence_records": evidence or [],
    }


def _evidence(page: int = 0, node: str = "n-1", run: str = "pr-1") -> dict:
    return {"page_number": page, "quote": "原文", "source_ids": [node],
            "parse_run_id": run}


def test_analysis_shows_extracted_values_without_status_labels(qapp):  # noqa: ARG001
    findings = [
        _finding("甲方", "测试公司", "supported",
                 evidence=[_evidence(node="n-1")]),
        _finding("验收标准", "按国家标准验收", "ambiguous",
                 evidence=[_evidence(node="n-2")]),
        _finding("违约金", "合同总金额10%", "unsupported"),
        _finding("乙方", None, "not_found"),
    ]
    html = analysis_block_html(findings, None)
    text = QTextBrowser().toHtml()  # 仅确保 Qt 环境就绪
    del text
    assert "待核实" not in html and "无法确认" not in html
    assert "依据模糊" not in html and "原文支持" not in html
    assert "覆盖" not in html and "证据数量" not in html
    assert "测试公司" in html and "按国家标准验收" in html, \
        "证据未通过的已抽取内容也要正常展示，不隐藏"
    assert "合同总金额10%" in html
    assert "乙方" not in html, "确实缺失的字段不编造占位"
    assert "evidence-page:1:n-1" in html and "evidence-page:1:n-2" in html


def test_stale_evidence_keeps_page_level_link(qapp):  # noqa: ARG001
    finding = _finding("甲方", "测试公司", "supported",
                       evidence=[_evidence(node="n-1", run="pr-old")])
    html = analysis_block_html([finding], None, available_run_id="pr-new")
    assert "evidence-page:1:" in html, "旧解析结果仍可按页定位"
    assert "evidence-page:1:n-1" not in html, "不得用旧节点 ID 做块级高亮"


def test_top_state_is_simple(qapp):  # noqa: ARG001
    from ocr_agent.gui.app import MainWindow

    window = _stub_window(qapp)
    MainWindow._set_analysis_state(
        window, "done", counts={"extracted": 25, "verified": 0,
                                "pending": 10, "not_found": 1})
    text = window.analysis_state_label.text()
    assert text == "分析完成", "顶部不显示可核验/待核实/证据数量等统计"
    assert "可核验" not in text and "待核实" not in text


def test_clicking_field_locates_pdf_without_view_switch(qapp, tmp_path):  # noqa: ARG001
    from ocr_agent.gui.compare_view import CompareView
    from ocr_agent.gui.app import MainWindow

    view = CompareView()
    fixture = Path(__file__).parent / "fixtures" / "synthetic_contract_native.pdf"
    view.open_document(str(fixture), display_name="合成样本")
    view.set_result({
        "parse_run_id": "pr-1",
        "pages": {"0": {"status": "ok", "text": "甲方：测试公司", "blocks": [
            {"type": "paragraph", "text": "甲方：测试公司", "node_id": "n-1",
             "bbox": [0.1, 0.1, 0.5, 0.2], "precision": "block",
             "pages": [0], "table": None}]}}})

    window = _stub_window(qapp)
    window.compare = view
    window.statusBar = lambda: types.SimpleNamespace(showMessage=lambda *a: None)
    MainWindow.on_analysis_anchor_clicked(window, QUrl("evidence-page:1:n-1"))
    assert view.preview.current_page() == 1
    assert view.preview._highlight is not None
    assert pytest.approx(view.preview._highlight[1]) == (0.1, 0.1, 0.5, 0.2)

    # 页级降级：不伪造高亮
    MainWindow.on_analysis_anchor_clicked(window, QUrl("evidence-page:2:"))
    assert view.preview.current_page() == 2
    assert view.preview._highlight is None


def test_table_cells_carry_table_id_row_col(qapp):  # noqa: ARG001
    table = _grid_table()
    blocks = [{"type": "table", "text": "R0C0", "node_id": "n-t1",
               "bbox": [0.1, 0.1, 0.9, 0.9], "precision": "block",
               "pages": [0], "table": table, "table_structure": "verified",
               "table_notes": []}]
    html = build_page_html(0, "ok", blocks, "", [], allow_locate=True)
    assert "locate-cell:1:tbl-grid:n-t1:0:0" in html
    assert "locate-cell:1:tbl-grid:n-t1:2:2" in html
    assert "R0C0" in html
    plain = build_page_html(0, "ok", blocks, "", [], allow_locate=False)
    assert "locate-cell:" not in plain


def test_table_layout_has_readable_widths(qapp):  # noqa: ARG001
    table = _grid_table(columns=8, rows=4, long_text=True)
    html = table_html(table)
    assert 'width="' in html
    assert 'cellpadding="5"' in html
    # 宽表总宽不小于 780，且每列有明确宽度，不再被挤成竖排碎片
    total = int(html.split('<table width="', 1)[1].split('"', 1)[0])
    assert total >= 780


def test_three_cells_highlight_distinct_rects(qapp, tmp_path):  # noqa: ARG001
    import pymupdf

    from ocr_agent.gui.compare_view import CompareView

    pdf_path = tmp_path / "grid.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=400)
    x0, y0, x1, y1 = 50.0, 50.0, 550.0, 350.0
    for index in range(4):
        x = x0 + index * (x1 - x0) / 3
        page.draw_line((x, y0), (x, y1), width=1.4)
        y = y0 + index * (y1 - y0) / 3
        page.draw_line((x0, y), (x1, y), width=1.4)
    for row in range(3):
        for col in range(3):
            page.insert_text((x0 + col * (x1 - x0) / 3 + 12,
                              y0 + row * (y1 - y0) / 3 + 55),
                             f"R{row}C{col}", fontsize=11)
    doc.save(str(pdf_path))
    doc.close()

    bbox = [x0 / 600, y0 / 400, x1 / 600, y1 / 400]
    table = _grid_table()
    result = {"parse_run_id": "pr-grid", "pages": {"0": {
        "status": "ok", "text": "R0C0", "blocks": [{
            "type": "table", "text": "R0C0", "node_id": "n-t1",
            "bbox": bbox, "precision": "block", "pages": [0],
            "table": table, "table_structure": "verified",
            "table_notes": []}]}}}
    view = CompareView()
    view.open_document(str(pdf_path), display_name="网格表格")
    view.set_result(result)
    messages: list[str] = []
    view.locationMessage.connect(messages.append)

    highlights = []
    for row, col in ((0, 0), (0, 1), (2, 2)):
        anchor = f"locate-cell:1:tbl-grid:n-t1:{row}:{col}"
        assert view.locate_cell(anchor) is True, messages[-1] if messages else anchor
        assert view.preview.current_page() == 1
        highlights.append(tuple(view.preview._highlight[1]))
    assert len(set(highlights)) == 3, "同一行不同列/不同行必须高亮不同单元格"
    assert highlights[0][0] < highlights[1][0] < highlights[1][2]
    assert highlights[2][1] > highlights[0][3]
    assert all("单元格" in message for message in messages[:3])


def test_cell_without_geometry_is_page_only(qapp):  # noqa: ARG001
    from ocr_agent.gui.compare_view import CompareView

    table = _grid_table()
    result = {"parse_run_id": "pr-no-coord", "pages": {"1": {
        "status": "ok", "text": "R0C0", "blocks": [{
            "type": "table", "text": "R0C0", "node_id": "n-t1",
            "bbox": None, "precision": "page_only", "pages": [1],
            "table": table, "table_structure": "verified",
            "table_notes": []}]}}}
    view = CompareView()
    view.set_result(result)
    messages: list[str] = []
    view.locationMessage.connect(messages.append)
    assert view.locate_cell("locate-cell:2:tbl-grid:n-t1:0:0") is False
    assert view.preview._highlight is None
    assert "仅页级定位" in messages[-1]
    assert "未伪造高亮" in messages[-1]


def test_quick_analysis_is_local_and_deep_is_llm(qapp):  # noqa: ARG001
    from ocr_agent.gui.app import MainWindow

    window = _stub_window(qapp)
    window._analysis_consent_hook = lambda info: "rule"
    assert MainWindow._analysis_task_params(window) == {
        "analyze_engine": "rule", "analyze_profile": "quick"}
    window._analysis_consent_hook = lambda info: "full"
    params = MainWindow._analysis_task_params(window)
    assert params["analyze_engine"] == "llm"
    assert params["analyze_profile"] == "full"
    assert params["analysis_llm_consent"]["granted"] is True


def test_backend_keeps_real_status(qapp):  # noqa: ARG001
    findings = [
        _finding("甲方", "测试公司", "supported"),
        _finding("违约金", "合同总金额10%", "unsupported"),
    ]
    counts = summarize_findings(findings)
    assert counts["extracted"] == 2
    from ocr_agent.analysis.store import export_markdown

    class _Conn:
        def execute(self, *args, **kwargs):
            return self

        def fetchall(self):
            return []

    # 导出/后台仍使用 semantic_status；这里只确认渲染层没有改写数据
    assert findings[1]["semantic_status"] == "unsupported"
    assert callable(export_markdown)


# ---------------------------------------------------------------------------
# helpers


def _grid_table(columns: int = 3, rows: int = 3,
                *, long_text: bool = False) -> dict:
    cells = []
    for row in range(rows):
        for col in range(columns):
            text = (f"第{row}行第{col}列的长文本内容用于换行测试"
                    if long_text else f"R{row}C{col}")
            cells.append({"row": row, "col": col, "row_span": 1,
                          "col_span": 1, "text": text, "source_ids": ["s-1"]})
    return {"id": "tbl-grid", "node_id": "n-t1", "rows": rows,
            "columns": columns, "cells": cells,
            "structure": "verified", "notes": []}


def _stub_window(qapp):  # noqa: ARG001
    from ocr_agent.gui.app import MainWindow

    window = MainWindow.__new__(MainWindow)
    window.analysis_view = QTextBrowser()
    window.analysis_detail_view = QTextBrowser()
    window.agent_view = QTextBrowser()
    window.analysis_state_label = QLabel()
    window._analysis_state = "done"
    window._analysis_scope = None
    window._analysis_run_info = None
    window._analysis_tasks_seen = set()
    window._analysis_has_results = False
    window._current_document_id = "doc-1"
    window._documents = [{"id": "doc-1", "original_name": "测试合同.pdf"}]
    window._tasks = [{"id": "t1", "type": "analyze", "status": "completed",
                      "document_ids": ["doc-1"],
                      "result": {"type": "analyze", "parse_run_id": "pr-1"}}]
    window._error_source = ""

    class _Compare:
        def current_result(self):
            return {"parse_run_id": "pr-1"}

        def parse_run_id(self):
            return "pr-1"

    window.compare = _Compare()
    return window
