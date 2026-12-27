"""分析结果 SQLite 持久化（阶段 3）。

表：findings / evidence_records / reviews
"""

from __future__ import annotations

import json
import sqlite3
import uuid

from ocr_agent.analysis.extract import extract_fields
from ocr_agent.analysis.qa import answer_question
from ocr_agent.analysis.evidence import create_evidence, validate_evidence_reference
from ocr_agent.analysis.schema import AnalysisResult, SemanticItem


# ---------------------------------------------------------------------------
# 保存


MAX_EVIDENCE_PER_FIELD = 4  # 同一字段最多保留的佐证位置（多页重复出现时）


def save_field_findings(conn: sqlite3.Connection, document_id: str,
                        parse_run_id: str,
                        ir_nodes: list[dict]) -> tuple[int, int]:
    """提取字段并保存 Finding + Evidence。返回 (findings_count, evidence_count)。

    - 分析范围 = 传入的全部 IR 节点（整份文档，不限首页）；
    - 同一字段的**同值**多页出现会各落一条证据（跨页佐证）；
    - 同一次解析运行重复分析时先清理该运行的旧字段结论，避免结果重复堆叠
      （字段结论以最近一次分析为准；历史解析运行的结论仍保留在库中）。
    """
    extracted = extract_fields(ir_nodes)
    _delete_field_findings_of_run(conn, document_id, parse_run_id)
    fc = ec = 0
    for item in extracted:
        fid = f"f-{uuid.uuid4().hex[:12]}"
        matches = (item.get("matches") or [{
            "node_id": item["node_id"], "page_number": item["page_number"],
            "quote": item["quote"],
            "precision": str(item.get("precision") or "page_only")}])
        evidence_ids: list[str] = []
        for match in matches[:MAX_EVIDENCE_PER_FIELD]:
            evidence = create_evidence(
                fid, document_id, parse_run_id, match["node_id"],
                match["page_number"], match["quote"],
                precision=str(match.get("precision") or "page_only"))
            conn.execute(
                "INSERT INTO evidence_records(id, finding_id, document_id, "
                "parse_run_id, source_ids, quote, page_number, location_status, "
                "created_at) VALUES(?,?,?,?,?,?,?,?,?)",
                (evidence["id"], fid, document_id, parse_run_id,
                 json.dumps(evidence["source_ids"]), evidence["quote"],
                 evidence["page_number"], evidence["location_status"], _now()))
            evidence_ids.append(evidence["id"])
            ec += 1
        conn.execute(
            "INSERT INTO findings(id, document_id, parse_run_id, kind, "
            "field_name, value, semantic_status, evidence_ids, review_status, "
            "created_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (fid, document_id, parse_run_id, "field",
             item["field_name"], item["value"], "supported",
             json.dumps(evidence_ids), "pending", _now()))
        fc += 1
    return fc, ec


def _delete_field_findings_of_run(conn: sqlite3.Connection, document_id: str,
                                  parse_run_id: str) -> None:
    """清理同一文档同一解析运行的旧字段结论（含其证据与核验记录）。"""
    rows = conn.execute(
        "SELECT id FROM findings WHERE document_id=? AND parse_run_id=? "
        "AND kind='field'", (document_id, parse_run_id)).fetchall()
    for row in rows:
        fid = row["id"] if not isinstance(row, tuple) else row[0]
        conn.execute("DELETE FROM evidence_records WHERE finding_id=?", (fid,))
        conn.execute("DELETE FROM reviews WHERE finding_id=?", (fid,))
        conn.execute("DELETE FROM findings WHERE id=?", (fid,))


def save_analysis_result(conn: sqlite3.Connection, result: AnalysisResult
                         ) -> tuple[int, int]:
    """保存任务包3 的语义分析结果（AnalysisRun + Findings + Evidence）。

    - 结构化载荷写入 ``findings.payload``；既有列（field_name/value/
      semantic_status）保持可读，旧 GUI/导出与历史记录不受影响；
    - 只落**通过校验**的证据（``evidence.verified``），未通过的不入库；
    - 仅清理同一文档同一次解析运行的旧字段结论，历史解析运行与人工核验
      记录不会被覆盖（跨运行结果保留在库中）；
    - 返回 (findings_count, evidence_count)。
    """
    _delete_field_findings_of_run(conn, result.document_id, result.parse_run_id)
    conn.execute(
        "INSERT INTO analysis_runs(id, document_id, parse_run_id, mode, analyzer, "
        "status, coverage_json, usage_json, warnings_json, error, created_at, "
        "timings_json) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
        (result.analysis_run_id, result.document_id, result.parse_run_id,
         result.mode, result.analyzer,
         "failed" if result.mode == "llm_failed" else "completed",
         json.dumps(result.coverage.model_dump(), ensure_ascii=False),
         json.dumps(result.usage.model_dump(), ensure_ascii=False),
         json.dumps(result.warnings, ensure_ascii=False),
         "；".join(result.errors) if result.errors else None,
         _now(),
         json.dumps(result.timings, ensure_ascii=False)))
    fc = ec = 0
    for item in result.items:
        fid = f"f-{uuid.uuid4().hex[:12]}"
        evidence_ids: list[str] = []
        for evidence in item.evidence:
            if not evidence.verified:
                continue  # 未通过程序校验的证据绝不入库
            record = create_evidence(
                fid, result.document_id, result.parse_run_id,
                evidence.node_id, evidence.page_number, evidence.quote,
                precision=evidence.precision)
            conn.execute(
                "INSERT INTO evidence_records(id, finding_id, document_id, "
                "parse_run_id, source_ids, quote, page_number, location_status, "
                "created_at) VALUES(?,?,?,?,?,?,?,?,?)",
                (record["id"], fid, result.document_id, result.parse_run_id,
                 json.dumps(record["source_ids"]), record["quote"],
                 record["page_number"], record["location_status"], _now()))
            evidence_ids.append(record["id"])
            ec += 1
        payload = item.payload()
        conn.execute(
            "INSERT INTO findings(id, document_id, parse_run_id, kind, "
            "field_name, value, semantic_status, evidence_ids, review_status, "
            "created_at, payload, analysis_run_id, analyzer) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (fid, result.document_id, result.parse_run_id, "field",
             item.key, item.value, item.status,
             json.dumps(evidence_ids), "pending", _now(),
             json.dumps(payload, ensure_ascii=False),
             result.analysis_run_id, result.analyzer))
        fc += 1
    return fc, ec


def get_analysis_run(conn: sqlite3.Connection, analysis_run_id: str) -> dict | None:
    row = conn.execute("SELECT * FROM analysis_runs WHERE id=?",
                       (analysis_run_id,)).fetchone()
    if row is None:
        return None
    item = dict(row)
    for key in ("coverage_json", "usage_json", "warnings_json", "timings_json"):
        try:
            item[key] = json.loads(item.get(key) or "null")
        except ValueError:
            item[key] = None
    return item


def save_qa_finding(conn: sqlite3.Connection, document_id: str,
                    parse_run_id: str, question: str,
                    answer_result: dict, *, kind: str = "qa",
                    payload: dict | None = None) -> str:
    """保存 Q&A / Agent 结果为 finding（kind=qa|agent），返回 finding_id。

    - 证据条目允许携带 node_id 与 precision（Agent 最终答案经程序校验后
      回绑真实节点）；无 node_id/精度不可靠时保持 page_only（仅页码+引文）；
    - semantic_status 直传（supported/ambiguous/not_found 等，如实展示）；
    - ``payload`` 为结构化补充信息（置信度、证据校验摘要、说明），写入
      findings.payload，不破坏既有列。
    """
    fid = f"f-{uuid.uuid4().hex[:12]}"
    evidence_ids = []
    for ev in answer_result.get("evidence", [])[:8]:
        eid = f"e-{uuid.uuid4().hex[:12]}"
        evidence_ids.append(eid)
        precision = str(ev.get("precision") or "")
        location_status = precision if precision in ("exact", "block") else "page_only"
        conn.execute(
            "INSERT INTO evidence_records(id, finding_id, document_id, "
            "parse_run_id, source_ids, quote, page_number, location_status, "
            "created_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (eid, fid, document_id, parse_run_id,
             json.dumps([str(ev.get("node_id", "") or "")]), ev.get("quote", ""),
             ev.get("page_number", 0), location_status, _now()))
    status = str(answer_result.get("status") or "ambiguous")
    if status not in ("supported", "ambiguous", "conflicting",
                      "not_found", "unsupported"):
        status = "ambiguous"
    conn.execute(
        "INSERT INTO findings(id, document_id, parse_run_id, kind, "
        "question, value, semantic_status, evidence_ids, review_status, "
        "created_at, payload) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        (fid, document_id, parse_run_id, kind, question,
         answer_result.get("answer", ""), status,
         json.dumps(evidence_ids), "pending", _now(),
         json.dumps(payload, ensure_ascii=False) if payload else None))
    return fid


# ---------------------------------------------------------------------------
# 查询


def get_findings(conn: sqlite3.Connection, document_id: str) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM findings WHERE document_id = ? ORDER BY created_at",
        (document_id,)).fetchall()
    results = []
    for row in rows:
        item = dict(row)
        item["evidence_ids"] = json.loads(item.get("evidence_ids") or "[]")
        if item.get("payload"):
            try:
                item["payload"] = json.loads(item["payload"])
            except ValueError:
                item["payload"] = None
        results.append(item)
    return results


def get_evidence_for_finding(conn: sqlite3.Connection, finding_id: str) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM evidence_records WHERE finding_id = ? ORDER BY created_at",
        (finding_id,)).fetchall()
    results = []
    for row in rows:
        item = dict(row)
        item["source_ids"] = json.loads(item.get("source_ids") or "[]")
        results.append(item)
    return results


def get_reviews_for_finding(conn: sqlite3.Connection, finding_id: str) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM reviews WHERE finding_id = ? ORDER BY created_at",
        (finding_id,)).fetchall()
    return [dict(row) for row in rows]


# ---------------------------------------------------------------------------
# 人工核验


def add_review(conn: sqlite3.Connection, finding_id: str, action: str,
               original_value: str | None = None,
               corrected_value: str | None = None,
               note: str = "") -> dict:
    if action not in ("confirmed", "corrected", "unassessable"):
        raise ValueError(f"非法核验操作: {action}")
    review_id = f"r-{uuid.uuid4().hex[:12]}"
    conn.execute(
        "INSERT INTO reviews(id, finding_id, action, original_value, "
        "corrected_value, note, created_at) VALUES(?,?,?,?,?,?,?)",
        (review_id, finding_id, action, original_value, corrected_value,
         note, _now()))
    # 更新 finding 状态
    if action == "confirmed":
        conn.execute("UPDATE findings SET review_status = 'confirmed' WHERE id = ?",
                     (finding_id,))
    elif action == "corrected":
        conn.execute("UPDATE findings SET review_status = 'corrected', "
                     "value = COALESCE(?, value) WHERE id = ?",
                     (corrected_value, finding_id))
    elif action == "unassessable":
        conn.execute("UPDATE findings SET review_status = 'unassessable' WHERE id = ?",
                     (finding_id,))
    return {"review_id": review_id, "finding_id": finding_id, "action": action}


# ---------------------------------------------------------------------------
# 导出


def export_json(conn: sqlite3.Connection, document_id: str) -> dict:
    findings = get_findings(conn, document_id)
    for f in findings:
        f["evidence_records"] = get_evidence_for_finding(conn, f["id"])
        f["reviews"] = get_reviews_for_finding(conn, f["id"])
    return {"document_id": document_id, "findings": findings}


def export_markdown(conn: sqlite3.Connection, document_id: str) -> str:
    data = export_json(conn, document_id)
    lines = [f"# 合同分析报告\n"]
    lines.append(f"文档 ID: {document_id}\n")
    for f in data.get("findings", []):
        kind = f.get("kind", "field")
        payload = f.get("payload") or {}
        name = payload.get("display_name") or f.get("field_name") or f.get("question") or f["id"]
        if payload.get("role_label"):
            name = f"{name}（{payload['role_label']}）"
        lines.append(f"\n## {name} ({kind})\n")
        lines.append(f"- **值**: {f.get('value') or '未找到明确值'}")
        lines.append(f"- **状态**: {f.get('semantic_status')} / 审核: {f.get('review_status')}")
        if payload.get("structured"):
            structured = {key: value for key, value in payload["structured"].items()
                          if value not in (None, "", [], {})}
            if structured:
                lines.append(f"- **结构化**: {json.dumps(structured, ensure_ascii=False)}")
        if payload.get("notes"):
            lines.append("- **提示**: " + "；".join(str(note) for note in payload["notes"]))
        if payload.get("refs"):
            lines.append("- **关联条款**: " + "、".join(payload["refs"]))
        for ev in f.get("evidence_records", []):
            lines.append(f"- **证据**: 第 {ev.get('page_number', 0) + 1} 页 — "
                         f"{ev.get('quote', '')[:100]}")
        for rv in f.get("reviews", []):
            lines.append(f"- **核验**: {rv.get('action')} — {rv.get('note', '')}")
    return "\n".join(lines)


def _now() -> str:
    from ocr_agent.db import now_iso
    return now_iso()
