"""任务包2 · T2-03/T2-04：DocumentIR 增量字段与一致性校验（纯数据，无 IO）。

保证：新增字段向后兼容（旧产物仍能通过校验）、坐标不可信时不会被标成
exact/block、跨页多来源必须按页序递增、表格单元格不得重叠。
"""

from __future__ import annotations

import pytest

from ocr_agent.parsing.models import DocumentIR, collect_ir_problems, validate_ir_dict


def _base_ir(**overrides) -> dict:
    ir = {
        "schema_version": "1.0",
        "document_id": "doc-x",
        "parse_run_id": "pr-x",
        "pages": [{"index": 0, "width_pt": 595.0, "height_pt": 842.0, "status": "ok"}],
        "nodes": [{"id": "n-0001", "type": "paragraph", "order": 1, "parent_id": None,
                   "text": "正文", "source_ids": ["s-0001"]}],
        "sources": [{"id": "s-0001", "node_id": "n-0001", "page": 0, "quote": "正文",
                     "bbox": None, "precision": "page_only", "raw_ref": None}],
        "tables": [],
    }
    ir.update(overrides)
    return ir


def test_legacy_ir_without_new_fields_still_valid():
    assert validate_ir_dict(_base_ir()) == []
    model = DocumentIR.model_validate(_base_ir())
    assert model.pages[0].text_origin == "native"
    assert model.pages[0].notes == []


def test_page_origin_and_notes_are_validated():
    ir = _base_ir()
    ir["pages"][0]["text_origin"] = "scan-vendor"   # 非法来源
    ir["pages"][0]["notes"] = "不是列表"
    problems = collect_ir_problems(ir)
    assert any("text_origin" in problem for problem in problems)
    assert any("notes" in problem for problem in problems)


def test_source_with_bbox_must_not_be_page_only():
    ir = _base_ir()
    ir["sources"][0]["bbox"] = [0.1, 0.1, 0.9, 0.2]
    problems = collect_ir_problems(ir)
    assert any("precision 应为 exact/block" in problem for problem in problems)


def test_multi_source_node_pages_must_ascend():
    ir = _base_ir()
    ir["pages"].append({"index": 1, "width_pt": 595.0, "height_pt": 842.0,
                        "status": "ok"})
    ir["sources"].append({"id": "s-0002", "node_id": "n-0001", "page": 1,
                          "quote": "续文", "bbox": None,
                          "precision": "page_only", "raw_ref": None})
    ir["nodes"][0]["source_ids"] = ["s-0001", "s-0002"]
    assert validate_ir_dict(ir) == []
    # 页序颠倒 → 必须拒绝（跨页关联错误）
    ir["nodes"][0]["source_ids"] = ["s-0002", "s-0001"]
    problems = collect_ir_problems(ir)
    assert any("页码必须递增" in problem for problem in problems)


def test_multi_source_node_rejects_duplicate_source():
    ir = _base_ir()
    ir["nodes"][0]["source_ids"] = ["s-0001", "s-0001"]
    problems = collect_ir_problems(ir)
    assert any("重复引用" in problem for problem in problems)


def test_table_structure_field_and_notes():
    ir = _base_ir()
    ir["nodes"][0]["type"] = "table"
    ir["tables"] = [{"id": "tbl-0001", "node_id": "n-0001", "rows": 1, "columns": 1,
                     "cells": [{"row": 0, "col": 0, "row_span": 1, "col_span": 1,
                                "text": "金额", "source_ids": ["s-0001"]}],
                     "structure": "partial", "notes": ["源表格各行列数不一致"]}]
    assert validate_ir_dict(ir) == []
    model = DocumentIR.model_validate(ir)
    assert model.tables[0].structure == "partial"

    ir["tables"][0]["structure"] = "guessed"   # 非法枚举
    assert any("structure" in problem for problem in collect_ir_problems(ir))


def test_table_overlapping_cells_rejected():
    ir = _base_ir()
    ir["nodes"][0]["type"] = "table"
    ir["tables"] = [{"id": "tbl-0001", "node_id": "n-0001", "rows": 2, "columns": 1,
                     "cells": [
                         {"row": 0, "col": 0, "row_span": 2, "col_span": 1,
                          "text": "A", "source_ids": ["s-0001"]},
                         {"row": 1, "col": 0, "row_span": 1, "col_span": 1,
                          "text": "B", "source_ids": ["s-0001"]},
                     ]}]
    problems = collect_ir_problems(ir)
    assert any("重叠" in problem for problem in problems)
    with pytest.raises(ValueError):
        DocumentIR.model_validate(ir)
