"""任务包3 · 合同类型差异与导出（离线）：施工/采购/一般合同的候选召回与结果表达。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pymupdf
import pytest

from conftest import data_env  # noqa: F401 - pytest 夹具
from ocr_agent import config, db
from ocr_agent.analysis.clause_index import build_index_from_nodes
from ocr_agent.analysis.engine import AnalyzeOptions, analyze_from_ir
from ocr_agent.analysis.store import export_json, export_markdown, save_analysis_result
from ocr_agent.parsing import parse_pdf
from ocr_agent.parsing.runner import load_ir

FIXTURES = Path(__file__).resolve().parent / "fixtures"
CONSTRUCTION = FIXTURES / "t3_construction_contract.pdf"
PURCHASE = FIXTURES / "t3_purchase_contract.pdf"


def _seed_parse(src: Path, doc_id: str) -> str:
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
    run = parse_pdf(doc_id)
    return run.id


def _nodes(run_id: str) -> list[dict]:
    ir = load_ir(run_id)
    sources = {source.id: source for source in ir.sources}
    return [{"id": node.id, "text": node.text, "type": node.type,
             "page": sources[node.source_ids[0]].page,
             "precision": sources[node.source_ids[0]].precision}
            for node in ir.nodes]


def test_construction_wording_reaches_candidates(data_env):  # noqa: F811
    """建设工程措辞（发包人/承包人/合同价款/工期）必须进入候选，不被截断。"""
    run_id = _seed_parse(CONSTRUCTION, "doc-t3cons")
    index = build_index_from_nodes("doc-t3cons", run_id, _nodes(run_id))
    groups, _ = index.build_groups()
    by_topic = {group.topic: group for group in groups}
    parties_text = " ".join(node.text for node in by_topic["parties"].nodes)
    assert "发包人" in parties_text and "承包人" in parties_text
    amount_text = " ".join(node.text for node in by_topic["amount"].nodes)
    assert "合同价款" in amount_text
    assert "工期" in " ".join(node.text for node in by_topic["time"].nodes)
    coverage = index.coverage(groups)
    assert coverage["pages_total"] == 3
    assert len(coverage["pages_with_candidates"]) == 3, "三页都应进入候选"


def test_purchase_wording_reaches_candidates(data_env):  # noqa: F811
    run_id = _seed_parse(PURCHASE, "doc-t3buy")
    index = build_index_from_nodes("doc-t3buy", run_id, _nodes(run_id))
    groups, _ = index.build_groups()
    by_topic = {group.topic: group for group in groups}
    parties_text = " ".join(node.text for node in by_topic["parties"].nodes)
    assert "买方" in parties_text and "卖方" in parties_text
    assert "总货款" in " ".join(node.text for node in by_topic["amount"].nodes)


def test_construction_rule_mode_finds_parties_and_amount(data_env):  # noqa: F811
    """规则兜底：原文同时写了"发包人（甲方）"时，规则仍能给出甲乙方与金额。"""
    run_id = _seed_parse(CONSTRUCTION, "doc-t3cons2")
    ir = load_ir(run_id)
    result = analyze_from_ir("doc-t3cons2", run_id, ir,
                             options=AnalyzeOptions(mode="rule"))
    assert result.mode == "rule_only"
    values = {item.value for item in result.items if item.value}
    assert "滨海新区建设投资有限公司" in values
    assert "恒泰建筑工程有限公司" in values
    assert any("2,000,000.00" in str(value) for value in values)
    # 所有确定性结论都必须有通过校验的证据
    for item in result.items:
        if item.status == "supported":
            assert item.evidence and all(ev.verified for ev in item.evidence)


def test_purchase_roles_keep_original_wording(data_env):  # noqa: F811
    """采购措辞：当事人保留原文角色（买方/卖方），金额取原文数字，不编造比例。"""
    run_id = _seed_parse(PURCHASE, "doc-t3buy2")
    ir = load_ir(run_id)
    result = analyze_from_ir("doc-t3buy2", run_id, ir,
                             options=AnalyzeOptions(mode="rule"))
    supported = [item for item in result.items if item.status == "supported"]
    roles = {(item.role_label, item.value) for item in supported
             if item.role_label and item.value}
    assert ("买方", "滨海市人民医院") in roles
    assert ("卖方", "恒信医疗设备有限公司") in roles
    assert any("300,000.00" in str(item.value) for item in supported if item.value)
    # 原文没有明确比例：不得凭空出现 ratio
    assert not any(item.structured.get("ratio") for item in supported)


def test_export_contains_semantic_details(data_env):  # noqa: F811
    run_id = _seed_parse(CONSTRUCTION, "doc-t3export")
    ir = load_ir(run_id)
    result = analyze_from_ir("doc-t3export", run_id, ir,
                             options=AnalyzeOptions(mode="rule"))
    with db.session(config.db_path()) as conn:
        save_analysis_result(conn, result)
        payload = export_json(conn, "doc-t3export")
        markdown = export_markdown(conn, "doc-t3export")
    assert payload["findings"]
    payloads = [f["payload"] for f in payload["findings"] if f.get("payload")]
    assert payloads and all("status" in item for item in payloads)
    assert "合同分析报告" in markdown
    assert "**状态**" in markdown
    json.dumps(payload, ensure_ascii=False)  # 必须可序列化
    assert "滨海新区建设投资有限公司" in markdown, "导出应包含抽到的字段值"
