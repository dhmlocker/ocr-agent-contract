"""任务包3 · T3-01：数据库增量迁移（向后兼容）测试。

模拟"任务包2 时代"的数据库（findings 无 payload/analysis_run_id/analyzer 列），
验证 init_db 能补列、旧记录仍可读、旧分析结论不被改写。
"""

from __future__ import annotations

import sqlite3

from ocr_agent import db
from ocr_agent.analysis.store import get_findings


def _legacy_db(path) -> None:
    conn = sqlite3.connect(str(path))
    conn.executescript("""
    CREATE TABLE documents (
        id TEXT PRIMARY KEY, sha256 TEXT NOT NULL UNIQUE, original_name TEXT NOT NULL,
        storage_rel_path TEXT NOT NULL, page_count INTEGER NOT NULL,
        size_bytes INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'ready',
        imported_at TEXT NOT NULL);
    CREATE TABLE findings (
        id TEXT PRIMARY KEY, document_id TEXT NOT NULL, parse_run_id TEXT NOT NULL,
        kind TEXT NOT NULL DEFAULT 'field', field_name TEXT, question TEXT,
        value TEXT, semantic_status TEXT NOT NULL DEFAULT 'pending',
        evidence_ids TEXT DEFAULT '[]', review_status TEXT DEFAULT 'pending',
        created_at TEXT NOT NULL);
    CREATE TABLE evidence_records (
        id TEXT PRIMARY KEY, finding_id TEXT NOT NULL, document_id TEXT NOT NULL,
        parse_run_id TEXT NOT NULL, source_ids TEXT DEFAULT '[]',
        quote TEXT NOT NULL, page_number INTEGER DEFAULT 0,
        location_status TEXT DEFAULT 'page_only', created_at TEXT NOT NULL);
    CREATE TABLE reviews (
        id TEXT PRIMARY KEY, finding_id TEXT NOT NULL, action TEXT NOT NULL,
        original_value TEXT, corrected_value TEXT, note TEXT DEFAULT '',
        created_at TEXT NOT NULL);
    """)
    conn.execute(
        "INSERT INTO documents VALUES('doc-old','sha-old','旧合同.pdf','documents/x.pdf',"
        "2,100,'ready','2026-01-01T00:00:00.000+00:00')")
    conn.execute(
        "INSERT INTO findings(id, document_id, parse_run_id, kind, field_name, value,"
        " semantic_status, evidence_ids, review_status, created_at) VALUES("
        "'f-old','doc-old','pr-old','field','party_a','旧甲方','supported','[]',"
        "'confirmed','2026-01-01T00:00:00.000+00:00')")
    conn.commit()
    conn.close()


def test_init_db_migrates_legacy_findings(tmp_path):
    db_path = tmp_path / "legacy.db"
    _legacy_db(db_path)

    db.init_db(db_path)

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(findings)")}
    assert {"payload", "analysis_run_id", "analyzer"} <= columns
    tables = {row["name"] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    assert "analysis_runs" in tables
    conn.close()

    with db.session(db_path) as session:
        findings = get_findings(session, "doc-old")
    assert len(findings) == 1
    legacy = findings[0]
    assert legacy["value"] == "旧甲方"
    assert legacy["review_status"] == "confirmed"
    assert legacy.get("payload") is None, "旧记录没有结构化载荷，读取时应为 None"
    assert legacy.get("analysis_run_id") is None


def test_init_db_is_idempotent(tmp_path):
    db_path = tmp_path / "twice.db"
    db.init_db(db_path)
    db.init_db(db_path)  # 重复迁移不应报错
    with db.session(db_path) as conn:
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(findings)")}
    assert "payload" in columns
