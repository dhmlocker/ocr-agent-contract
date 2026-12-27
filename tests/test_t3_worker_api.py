"""任务包3 · T3-05：Worker/API/落库链路（离线；模型用脚本化假客户端）。

覆盖：规则模式落库、授权模式调用、授权无效 fail-closed、重复分析不堆叠、
findings 返回结构化载荷与分析版本、API 外发闸门。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pymupdf
import pytest

from conftest import data_env  # noqa: F401 - pytest 夹具
from ocr_agent import config, db
from ocr_agent.agent.llm import LlmReply
from ocr_agent.analysis.llm_extract import (
    build_analysis_consent,
    describe_analysis_llm_call,
)
from ocr_agent.analysis.store import (
    get_analysis_run,
    get_evidence_for_finding,
    get_findings,
)
from ocr_agent.parsing import parse_pdf
from ocr_agent.worker.__main__ import _run_analyze_task

CROSSPAGE_PDF = Path(__file__).resolve().parent / "fixtures" / "t2_crosspage_analysis.pdf"


class FakeLlm:
    def __init__(self, items: list[dict]) -> None:
        self.items = items
        self.calls = 0
        self.model_id = "fake-deepseek-v3"

    def chat(self, messages: list[dict], temperature: float = 0.2) -> LlmReply:
        self.calls += 1
        return LlmReply(content=json.dumps({"items": self.items}, ensure_ascii=False),
                        model=self.model_id, elapsed_s=0.01, total_tokens=64)


def _seed(doc_id: str = "doc-t3worker") -> tuple[str, str]:
    data = CROSSPAGE_PDF.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    rel = f"documents/{sha}.pdf"
    target = config.data_dir() / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        page_count = pdf.page_count
    with db.session(config.db_path()) as conn:
        db.insert_document(conn, doc_id=doc_id, sha256=sha,
                           original_name=CROSSPAGE_PDF.name,
                           storage_rel_path=rel, page_count=page_count,
                           size_bytes=len(data))
    run = parse_pdf(doc_id)
    return doc_id, run.id


def _llm_items(run_id: str) -> list[dict]:
    """按真实 IR 节点构造模型输出（避免写死 node_id/页码）。"""
    from ocr_agent.parsing.runner import load_ir

    ir = load_ir(run_id)
    sources = {source.id: source for source in ir.sources}
    for node in ir.nodes:
        if "甲方" in node.text:
            page = sources[node.source_ids[0]].page
            return [{
                "key": "party:甲方", "category": "basic", "display_name": "甲方",
                "role_label": "甲方", "value": "星河测试科技有限公司",
                "structured": {}, "status": "supported",
                "evidence": [{"node_id": node.id, "page_number": page + 1,
                              "quote": node.text}],
                "refs": [], "notes": []}]
    raise AssertionError("样本中应有甲方条款")


def _consent(doc_id: str, run_id: str) -> dict:
    info = describe_analysis_llm_call(document_name="跨页样本",
                                      parse_run_id=run_id,
                                      document_id=doc_id)
    return build_analysis_consent(info)


def test_rule_mode_analysis_persists_structured_payload(data_env):  # noqa: F811
    doc_id, run_id = _seed()
    status, result, error = _run_analyze_task({
        "id": "task-t3-rule", "document_ids": [doc_id],
        "params": {"analyze_engine": "rule"}})

    assert status == "completed" and error is None
    assert result["analyze_mode"] == "rule_only"
    assert result["findings_count"] > 0
    assert result["analyzed_page_count"] == 3
    # 原文有付款安排（30%/余款）→ 应给出付款表；无付款要素时为 None
    if result.get("payments"):
        assert result["payment_table"]["headers"][0] == "期次"

    with db.session(config.db_path()) as conn:
        findings = get_findings(conn, doc_id)
        analysis_run = get_analysis_run(conn, result["analysis_run_id"])
        evidence_pages = {
            row["page_number"] for row in conn.execute(
                "SELECT page_number FROM evidence_records WHERE document_id=?",
                (doc_id,)).fetchall()}
    assert findings and all(f["payload"] for f in findings), \
        "新结果必须带结构化载荷（旧记录允许为空）"
    statuses = {f["semantic_status"] for f in findings}
    assert "supported" in statuses
    assert evidence_pages >= {1, 2}, "跨页证据必须全部落库"
    assert analysis_run is not None
    assert analysis_run["parse_run_id"] == run_id
    assert analysis_run["mode"] == "rule_only"
    assert analysis_run["coverage_json"]["pages_total"] == 3
    payload = findings[0]["payload"]
    assert payload["key"] and payload["status"]


def test_llm_mode_uses_consent_and_saves_verified_evidence(data_env):  # noqa: F811
    doc_id, run_id = _seed(doc_id="doc-t3llm")
    client = FakeLlm(_llm_items(run_id))
    status, result, error = _run_analyze_task({
        "id": "task-t3-llm", "document_ids": [doc_id],
        "params": {"analyze_engine": "llm",
                   "analysis_llm_consent": _consent(doc_id, run_id)}},
        llm_client=client)

    assert status == "completed" and error is None
    assert client.calls >= 1
    assert result["analyze_mode"] == "llm"
    assert result["usage"]["calls"] >= 1
    with db.session(config.db_path()) as conn:
        findings = get_findings(conn, doc_id)
    # 模型结果可能已与同值规则结果合并（source=rule+llm），两种都算模型参与
    llm_items = [f for f in findings if f["payload"]
                 and f["payload"].get("source") in ("llm", "rule+llm")]
    assert llm_items, "模型结果应落库"
    assert all(f["semantic_status"] == "supported" for f in llm_items)
    with db.session(config.db_path()) as conn:
        evidence = [ev for f in llm_items
                    for ev in get_evidence_for_finding(conn, f["id"])]
    assert evidence, "确定性结论必须有落库证据"
    assert all(ev["location_status"] in ("block", "exact", "page_only")
               for ev in evidence)


def test_llm_mode_fails_closed_without_consent(data_env):  # noqa: F811
    doc_id, run_id = _seed(doc_id="doc-t3noconsent")
    client = FakeLlm(_llm_items(run_id))
    status, result, error = _run_analyze_task({
        "id": "task-t3-noauth", "document_ids": [doc_id],
        "params": {"analyze_engine": "llm"}}, llm_client=client)

    assert status == "failed"
    assert result is None
    assert "授权" in (error or "")
    assert client.calls == 0, "未授权时不得发起任何模型调用"


def test_llm_mode_fails_closed_with_consent_bound_to_other_run(data_env):  # noqa: F811
    doc_id, run_id = _seed(doc_id="doc-t3wrongrun")
    client = FakeLlm(_llm_items(run_id))
    bad = dict(_consent(doc_id, run_id), parse_run_id="pr-somewhere-else")
    status, result, error = _run_analyze_task({
        "id": "task-t3-wrongrun", "document_ids": [doc_id],
        "params": {"analyze_engine": "llm", "analysis_llm_consent": bad}},
        llm_client=client)

    assert status == "failed"
    assert "授权无效" in (error or "")
    assert client.calls == 0


def test_reanalysis_does_not_duplicate_findings(data_env):  # noqa: F811
    doc_id, _ = _seed(doc_id="doc-t3repeat")
    first = _run_analyze_task({"id": "t1", "document_ids": [doc_id],
                               "params": {"analyze_engine": "rule"}})[1]
    second = _run_analyze_task({"id": "t2", "document_ids": [doc_id],
                                "params": {"analyze_engine": "rule"}})[1]
    with db.session(config.db_path()) as conn:
        findings = get_findings(conn, doc_id)
        runs = conn.execute("SELECT COUNT(*) AS n FROM analysis_runs "
                            "WHERE document_id=?", (doc_id,)).fetchone()["n"]
    assert first["findings_count"] == second["findings_count"]
    assert len(findings) == second["findings_count"], "同一解析运行不得堆叠重复结论"
    assert runs == 2, "每次分析都要留下可追溯的分析版本"


def test_analysis_result_survives_restart(data_env):  # noqa: F811
    """结果从磁盘恢复：重新连接数据库后仍能读到载荷与分析版本。"""
    doc_id, _ = _seed(doc_id="doc-t3restart")
    _run_analyze_task({"id": "t1", "document_ids": [doc_id],
                       "params": {"analyze_engine": "rule"}})
    with db.session(config.db_path()) as conn:
        findings = get_findings(conn, doc_id)
        newest = conn.execute(
            "SELECT id FROM analysis_runs WHERE document_id=? "
            "ORDER BY created_at DESC LIMIT 1", (doc_id,)).fetchone()
        analysis_run = get_analysis_run(conn, newest["id"])
    assert findings[0]["payload"]["category"] in ("basic", "payment", "clause")
    assert analysis_run["document_id"] == doc_id
    assert analysis_run["coverage_json"]["nodes_total"] > 0


# ---------------------------------------------------------------------------
# API 外发闸门


@pytest.fixture()
def api_client(data_env, monkeypatch):  # noqa: F811
    pytest.importorskip("fastapi.testclient")
    monkeypatch.setenv("OCR_AGENT_API_TOKEN", "t3-token")
    from fastapi.testclient import TestClient

    from ocr_agent.api import create_app

    app = create_app()
    client = TestClient(app, headers={"X-Access-Token": "t3-token"})
    yield client
    client.close()


def test_api_rejects_llm_analysis_without_consent(api_client):
    doc_id, _ = _seed(doc_id="doc-t3api")
    response = api_client.post("/tasks", json={
        "type": "analyze", "document_ids": [doc_id],
        "idempotency_key": "t3-api-noconsent",
        "params": {"analyze_engine": "llm"}})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "LLM_CONSENT_REQUIRED"


def test_api_rejects_consent_bound_to_other_run(api_client):
    doc_id, run_id = _seed(doc_id="doc-t3api2")
    bad = dict(_consent(doc_id, run_id), parse_run_id="pr-other")
    response = api_client.post("/tasks", json={
        "type": "analyze", "document_ids": [doc_id],
        "idempotency_key": "t3-api-badconsent",
        "params": {"analyze_engine": "llm", "analysis_llm_consent": bad}})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "LLM_CONSENT_REQUIRED"


def test_api_allows_rule_only_analysis(api_client):
    doc_id, _ = _seed(doc_id="doc-t3api3")
    response = api_client.post("/tasks", json={
        "type": "analyze", "document_ids": [doc_id],
        "idempotency_key": "t3-api-rule",
        "params": {"analyze_engine": "rule"}})
    assert response.status_code == 201
    assert response.json()["status"] in ("queued", "running", "completed")


def test_api_allows_authorized_llm_analysis(api_client):
    doc_id, run_id = _seed(doc_id="doc-t3api4")
    response = api_client.post("/tasks", json={
        "type": "analyze", "document_ids": [doc_id],
        "idempotency_key": "t3-api-llm",
        "params": {"analyze_engine": "llm",
                   "analysis_llm_consent": _consent(doc_id, run_id)}})
    assert response.status_code == 201


def test_findings_endpoint_returns_payload_and_analysis_run(api_client):
    doc_id, _ = _seed(doc_id="doc-t3api5")
    _run_analyze_task({"id": "t-findings", "document_ids": [doc_id],
                       "params": {"analyze_engine": "rule"}})
    response = api_client.get(f"/documents/{doc_id}/findings")
    assert response.status_code == 200
    data = response.json()
    assert data["findings"]
    assert data["analysis_run"]["mode"] == "rule_only"
    payloads = [f["payload"] for f in data["findings"] if f.get("payload")]
    assert payloads and all("status" in payload for payload in payloads)
