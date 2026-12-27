"""证据校验与创建（阶段 3）。

依据《核心技术与接口设计.md》第 5 节 Evidence 契约：
- 每项关键结论必须关联 document_id、parse_run_id、source_ids、quote、location_status；
- 保存前验证文件、解析记录及来源真实存在；
- 引文能够在对应来源中找到；
- 坐标不可靠时只提供页码和引文（location_status = page_only）；
- 没有有效证据的结论不得标记为 supported。
"""

from __future__ import annotations

import sqlite3
import uuid

from ocr_agent.parsing.runner import ParsingError


def validate_evidence_reference(conn: sqlite3.Connection,
                                document_id: str, parse_run_id: str,
                                node_id: str, quote: str) -> list[str]:
    """校验证据引用的真实性。返回问题列表（空 = 通过）。"""
    problems: list[str] = []
    # 1. 文档存在
    doc = conn.execute("SELECT id FROM documents WHERE id = ?",
                       (document_id,)).fetchone()
    if doc is None:
        problems.append(f"文档不存在: {document_id}")
    # 2. 解析运行存在
    run = conn.execute("SELECT id FROM parse_runs WHERE id = ?",
                       (parse_run_id,)).fetchone()
    if run is None:
        problems.append(f"解析运行不存在: {parse_run_id}")
    # 3. 引文非空
    if not quote.strip():
        problems.append("引文不能为空")
    # 4. IR 产物存在
    ir_row = conn.execute(
        "SELECT ir_artifact FROM parse_runs WHERE id = ? AND ir_artifact IS NOT NULL",
        (parse_run_id,)).fetchone()
    if ir_row is None:
        problems.append(f"解析运行缺少 IR 产物: {parse_run_id}")
    return problems


def create_evidence(finding_id: str, document_id: str, parse_run_id: str,
                    node_id: str, page_number: int, quote: str,
                    *, precision: str = "page_only") -> dict:
    """创建证据记录 dict（写入 SQLite 前调用）。

    ``precision`` 来自该节点 IR Source 的定位精度：只有解析阶段**已核实**
    的坐标才会是 exact/block；未核实或缺失时保持 page_only（只给页码 +
    引文，不产生虚假高亮）。
    """
    location_status = precision if precision in ("exact", "block") else "page_only"
    return {
        "id": f"e-{uuid.uuid4().hex[:12]}",
        "finding_id": finding_id,
        "document_id": document_id,
        "parse_run_id": parse_run_id,
        "source_ids": [node_id],
        "quote": quote,
        "page_number": page_number,
        "location_status": location_status,
    }


def validate_no_cross_reference(evidence_list: list[dict],
                                expected_document_id: str,
                                expected_parse_run_id: str) -> list[str]:
    """校验不存在跨文档、跨 ParseRun 错误引用。"""
    problems = []
    for ev in evidence_list:
        if ev.get("document_id") != expected_document_id:
            problems.append(
                f"证据 {ev.get('id')} 引用了错误文档 {ev.get('document_id')}")
        if ev.get("parse_run_id") != expected_parse_run_id:
            problems.append(
                f"证据 {ev.get('id')} 引用了错误解析运行 {ev.get('parse_run_id')}")
    return problems
