"""任务包2 · T2-05：解析结果展示与质量反馈（渲染单测 + 离屏 GUI 测试）。

只验证"数据 → 呈现"的正确性与"无可信坐标不伪造高亮"的边界；
真实桌面交互体验由用户验收。
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtCore import QUrl  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from ocr_agent.gui.rendering import (  # noqa: E402
    build_page_html,
    doc_summary_html,
    page_status_text,
    quality_line_html,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
NATIVE_PDF = FIXTURES / "synthetic_contract_native.pdf"


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


TABLE = {
    "id": "tbl-0002", "node_id": "n-0002", "rows": 2, "columns": 2,
    "cells": [
        {"row": 0, "col": 0, "row_span": 1, "col_span": 1, "text": "项目", "source_ids": []},
        {"row": 0, "col": 1, "row_span": 1, "col_span": 1, "text": "金额", "source_ids": []},
        {"row": 1, "col": 0, "row_span": 1, "col_span": 1, "text": "维护费", "source_ids": []},
        {"row": 1, "col": 1, "row_span": 1, "col_span": 1, "text": "30000", "source_ids": []},
    ],
    "structure": "partial", "notes": ["源表格各行列数不一致，结构按最宽行保留"],
}


def _result() -> dict:
    return {
        "type": "parse",
        "document_id": "doc-x",
        "parse_run_id": "pr-x",
        "parse_status": "partial",
        "engine": "mineru-cloud",
        "pages": {
            "0": {
                "status": "ok", "text_origin": "cloud", "notes": [], "nodes": 2,
                "empty": False,
                "text": "合成标题\n项目 | 金额",
                "blocks": [
                    {"type": "title", "text": "合成标题", "node_id": "n-0001",
                     "bbox": [0.1, 0.1, 0.9, 0.2], "precision": "block",
                     "pages": [0], "table": None, "table_structure": None,
                     "table_notes": []},
                    {"type": "table", "text": "项目 | 金额", "node_id": "n-0002",
                     "bbox": None, "precision": "page_only", "pages": [0],
                     "table": TABLE, "table_structure": "partial",
                     "table_notes": TABLE["notes"]},
                ],
            },
            "1": {
                "status": "ok", "text_origin": "cloud",
                "notes": ["该页无文本块（云端版面检测为空页）"], "nodes": 0,
                "empty": True, "text": "", "blocks": [],
            },
        },
        "quality": {
            "coordinate": {"status": "verified", "space": "normalized_1000",
                           "reason": "全部条目合法"},
            "pages_with_notes": [1],
            "tables_partial": ["tbl-0002"],
            "missing_blocks": 0,
        },
    }


# ---------------------------------------------------------------------------
# 纯渲染


def test_page_status_text_distinguishes_empty_and_failed():
    assert page_status_text("ok", True) == "解析成功"
    assert page_status_text("ok", False) == "空页（未识别到文字）"
    assert page_status_text("failed", False) == "识别失败"
    assert page_status_text("ocr_pending", False) == "未识别（待 OCR）"
    assert "未解析" in page_status_text("未解析", False)


def test_build_page_html_renders_structure_quality_and_locate():
    html = build_page_html(0, "ok", _result()["pages"]["0"]["blocks"],
                           "合成标题", [], doc_summary="<p>d</p>",
                           page_notes=[], text_origin="cloud", allow_locate=True)
    assert "第 1 页" in html, "仅保留极简页标（技术行已移除）"
    assert "本页文字来源" not in html, "文字来源属技术信息，移入解析摘要"
    assert "<h3>合成标题</h3>" in html, "标题应保留为标题层级"
    assert "行span" not in html
    assert "30000" in html, "表格单元格应结构化呈现"
    assert "行列数不一致" in html, "表格质量提示应显示"
    assert "locate:1:n-0001" in html, "已核实坐标的块应提供定位链接（1 起页码）"
    assert "⌖ 定位" not in html, "段落定位不再显示图标文字（整行可点击）"


def test_build_page_html_marks_empty_page_and_notes():
    page = _result()["pages"]["1"]
    html = build_page_html(1, "ok", page["blocks"], "", [],
                           page_notes=page["notes"], text_origin="cloud")
    # 任务包5：正文不再含状态/质量/来源等技术行（移入解析摘要与高级详情）
    assert "本页无文本内容" in html
    assert "云端版面检测为空页" not in html
    assert "本页文字来源" not in html


def test_build_page_html_failed_and_pending_pages():
    failed = build_page_html(0, "failed", [], "", [])
    assert "识别失败" in failed and "本页识别失败" in failed
    pending = build_page_html(0, "ocr_pending", [], "", [])
    assert "本页尚未识别" in pending
    unparsed = build_page_html(0, "未解析", [], "", [])
    assert "本页无文本内容" in unparsed


def test_doc_summary_and_quality_line():
    summary = doc_summary_html(_result())
    assert "部分完成" in summary
    assert "空页 1 页" in summary
    quality = quality_line_html(_result())
    assert "原文坐标已核实" in quality
    assert "结构不完整的表格 1 个" in quality

    result = _result()
    result["quality"]["coordinate"] = {"status": "unverified"}
    assert "原文坐标未核实" in quality_line_html(result)


# ---------------------------------------------------------------------------
# 离屏 GUI：对照页联动与定位


def test_compare_view_status_notes_and_locate(qapp):  # noqa: ARG001
    from ocr_agent.gui.compare_view import CompareView

    view = CompareView()
    view.open_document(str(NATIVE_PDF), display_name="合成样本")
    view.set_result(_result())

    text = view.ocr_view.toPlainText()
    assert "合成标题" in text
    # 任务包5：正文不再有文档级技术行（部分完成/坐标核实/来源/页码导航堆）
    assert "部分完成" not in text
    assert "原文坐标已核实" not in text
    assert "页码导航" not in text

    # 有已核实坐标 → 跳页并高亮
    assert view.handle_anchor(QUrl("locate:1:n-0001")) is None
    assert view.preview.current_page() == 1
    assert view.preview._highlight is not None
    assert view.preview._highlight[1] == (0.1, 0.1, 0.9, 0.2)

    # 无坐标的块 → 仅跳页，不产生高亮
    view.preview.clear_highlight()
    view.locate_block("locate:1:n-0002")
    assert view.preview.current_page() == 1
    assert view.preview._highlight is None, "无已核实坐标时不得伪造高亮"

    # 空页：切到第 2 页应显示空页状态与提示
    view.go_to_page(2)
    text2 = view.ocr_view.toPlainText()
    assert "本页无文本内容" in text2, "空页以用户占位说明呈现"
    assert "云端版面检测为空页" not in text2, "页级质量提示移入解析摘要"
