"""阶段 3 回归测试：问答引擎与分析结果落库。

背景（真实界面验收暴露）：save_field_findings / save_qa_finding 的 INSERT
存在占位符数量与参数错位、worker 读取 params 为 NULL 时崩溃、问答检索词
无法命中等缺陷；此前无任何测试执行过这些路径。本文件补齐：
- 问答题库（尾款/甲方/总价款/未找到如实回答）；
- findings / evidence_records / reviews 落库与读取全链路。
"""

from __future__ import annotations

import hashlib

import pymupdf
import pytest

from conftest import NATIVE_PDF
from ocr_agent import config, db
from ocr_agent.parsing import parse_pdf
from ocr_agent.parsing.runner import load_ir
from ocr_agent.search.fts import get_latest_parse_run_id
from ocr_agent.analysis.qa import _extract_question_keywords, answer_question
from ocr_agent.analysis.store import (
    add_review,
    get_evidence_for_finding,
    get_findings,
    get_reviews_for_finding,
    save_field_findings,
    save_qa_finding,
)


@pytest.fixture()
def parsed_doc(data_env):
    """解析合成原生 PDF 并建立 FTS 索引，返回 (doc_id, run_id)。"""
    data = NATIVE_PDF.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    rel = f"documents/{sha}.pdf"
    target = config.data_dir() / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        page_count = pdf.page_count
    doc_id = "doc-qa-test001"
    with db.session(config.db_path()) as conn:
        db.insert_document(conn, doc_id=doc_id, sha256=sha,
                           original_name=NATIVE_PDF.name, storage_rel_path=rel,
                           page_count=page_count, size_bytes=len(data))
    run = parse_pdf(doc_id)
    assert run.status == "completed"
    return doc_id, run.id


# --------------------------------------------------------------- 检索词提取

def test_question_keywords_include_domain_terms():
    """问题分段整串无法命中原文时，应补充模式词表中的领域词。"""
    kws = _extract_question_keywords("尾款何时支付？")
    assert "尾款" in kws, "应补充领域词“尾款”作为检索词"
    assert "甲方" in _extract_question_keywords("甲方是谁？")


# ---------------------------------------------------------------- 问答引擎

def test_answer_question_final_payment(parsed_doc):
    doc_id, _ = parsed_doc
    with db.session(config.db_path()) as conn:
        result = answer_question(doc_id, "尾款何时支付？", conn)
    assert result["status"] == "supported", result
    assert "尾款" in result["answer"]
    assert result["evidence"], "应携带证据片段"


def test_answer_question_party_and_amount(parsed_doc):
    doc_id, _ = parsed_doc
    with db.session(config.db_path()) as conn:
        party = answer_question(doc_id, "甲方是谁？", conn)
        amount = answer_question(doc_id, "合同总价款是多少？", conn)
    assert party["status"] == "supported" and "星河科技" in party["answer"]
    assert amount["status"] == "supported" and "壹拾万" in amount["answer"]


def test_answer_question_not_found_honest(parsed_doc):
    """合同中没有的内容必须如实回答未找到，不得编造。"""
    doc_id, _ = parsed_doc
    with db.session(config.db_path()) as conn:
        result = answer_question(doc_id, "月亮上有几只兔子？", conn)
    assert result["status"] == "not_found"
    assert not result["evidence"]


# ------------------------------------------------------------ 落库全链路

def test_save_qa_finding_roundtrip(parsed_doc):
    """问答结果保存为 finding + evidence（回归：INSERT 列数/参数错位）。"""
    doc_id, run_id = parsed_doc
    with db.session(config.db_path()) as conn:
        answer = answer_question(doc_id, "甲方是谁？", conn)
        rid = get_latest_parse_run_id(conn, doc_id) or run_id
        fid = save_qa_finding(conn, doc_id, rid, "甲方是谁？", answer)
        findings = get_findings(conn, doc_id)
        evidence = get_evidence_for_finding(conn, fid)
    qa = next(f for f in findings if f["id"] == fid)
    assert qa["kind"] == "qa"
    assert qa["question"] == "甲方是谁？"
    assert qa["value"] == answer["answer"]
    assert qa["review_status"] == "pending"
    assert evidence, "问答证据应落库"


def test_save_field_findings_and_review_roundtrip(parsed_doc):
    """字段提取落库 + 人工核验（确认/更正）全链路。"""
    doc_id, run_id = parsed_doc
    ir = load_ir(run_id)
    ir_nodes = [
        {**n.model_dump(), "page": next(
            s.page for s in ir.sources if s.id == n.source_ids[0])}
        for n in ir.nodes
    ]
    with db.session(config.db_path()) as conn:
        fc, ec = save_field_findings(conn, doc_id, run_id, ir_nodes)
        # 任务包2：同一字段在后续页面重复出现时，会额外落"佐证"证据（ec >= fc）
        assert fc > 0 and ec >= fc
        findings = get_findings(conn, doc_id)
        assert len(findings) == fc
        for f in findings:
            evs = get_evidence_for_finding(conn, f["id"])
            assert len(evs) >= 1, "每个字段至少要有一条落库证据"
            assert all(ev["page_number"] >= 0 for ev in evs)
        party_a = next(f for f in findings if f["field_name"] == "party_a")
        party_a_pages = sorted(ev["page_number"]
                               for ev in get_evidence_for_finding(conn, party_a["id"]))
        assert party_a_pages == [0, 1], \
            "合成样本中甲方在两页都出现，应保留两页证据（整份文档参与分析）"

        names = {f["field_name"] for f in findings}
        assert {"party_a", "party_b", "total_amount_text"} <= names

        # 人工核验：确认一条、更正一条
        target = next(f for f in findings if f["field_name"] == "party_a")
        add_review(conn, target["id"], "confirmed", note="测试确认")
        target2 = next(f for f in findings if f["field_name"] == "party_b")
        add_review(conn, target2["id"], "corrected",
                   corrected_value="更正后的乙方", note="测试更正")

        findings2 = get_findings(conn, doc_id)
        reviews_a = get_reviews_for_finding(
            conn, next(f["id"] for f in findings2 if f["field_name"] == "party_a"))
        reviews_b = get_reviews_for_finding(
            conn, next(f["id"] for f in findings2 if f["field_name"] == "party_b"))
        party_b = next(f for f in findings2 if f["field_name"] == "party_b")

    assert any(rv["action"] == "confirmed" for rv in reviews_a)
    assert any(rv["action"] == "corrected" for rv in reviews_b)
    assert party_b["review_status"] == "corrected"
    assert party_b["value"] == "更正后的乙方", "更正后应更新字段值"
