"""SQLite 持久层（WAL）。API 与 Worker 以独立短连接并发访问同一数据库文件。

依据《核心技术与接口设计.md》第 8 节：
- Worker 领取任务用原子条件更新（claim 时校验 status='queued'）；
- 每次状态变更写 task_events，可复查；
- 数据库不保存模型密钥、不保存合同正文（阶段 1 只存文档元数据与任务记录）。
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

SCHEMA_VERSION = "1"

TERMINAL_STATUSES = frozenset({"completed", "partial", "needs_human",
                               "failed", "cancelled"})

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL UNIQUE,
    original_name TEXT NOT NULL,
    storage_rel_path TEXT NOT NULL,
    page_count INTEGER NOT NULL,
    size_bytes INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'ready',
    imported_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    type TEXT NOT NULL,
    document_ids TEXT NOT NULL DEFAULT '[]',
    idempotency_key TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    progress REAL NOT NULL DEFAULT 0.0,
    progress_detail TEXT NOT NULL DEFAULT '', 
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    stop_reason TEXT,
    result TEXT
);
CREATE TABLE IF NOT EXISTS task_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL,
    at TEXT NOT NULL,
    from_status TEXT,
    to_status TEXT,
    detail TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS parse_runs (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    engine TEXT NOT NULL,
    engine_version TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    requested_pages TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL,
    failed_pages TEXT NOT NULL DEFAULT '[]',
    raw_artifact TEXT NOT NULL,
    ir_artifact TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_parse_runs_doc ON parse_runs(document_id, created_at);
CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status, created_at);
CREATE INDEX IF NOT EXISTS idx_events_task ON task_events(task_id, id);
CREATE VIRTUAL TABLE IF NOT EXISTS content_fts USING fts5(
    text,
    node_id UNINDEXED,
    document_id UNINDEXED,
    parse_run_id UNINDEXED,
    page_number UNINDEXED,
    quote UNINDEXED
);
CREATE TABLE IF NOT EXISTS findings (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    parse_run_id TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'field',
    field_name TEXT,
    question TEXT,
    value TEXT,
    semantic_status TEXT NOT NULL DEFAULT 'pending',
    evidence_ids TEXT DEFAULT '[]',
    review_status TEXT DEFAULT 'pending',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS evidence_records (
    id TEXT PRIMARY KEY,
    finding_id TEXT NOT NULL,
    document_id TEXT NOT NULL,
    parse_run_id TEXT NOT NULL,
    source_ids TEXT DEFAULT '[]',
    quote TEXT NOT NULL,
    page_number INTEGER DEFAULT 0,
    location_status TEXT DEFAULT 'page_only',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reviews (
    id TEXT PRIMARY KEY,
    finding_id TEXT NOT NULL,
    action TEXT NOT NULL,
    original_value TEXT,
    corrected_value TEXT,
    note TEXT DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS analysis_runs (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    parse_run_id TEXT NOT NULL,
    mode TEXT NOT NULL,
    analyzer TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'completed',
    coverage_json TEXT NOT NULL DEFAULT '{}',
    usage_json TEXT NOT NULL DEFAULT '{}',
    warnings_json TEXT NOT NULL DEFAULT '[]',
    error TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_analysis_runs_doc ON analysis_runs(document_id, created_at);
CREATE INDEX IF NOT EXISTS idx_findings_doc ON findings(document_id, created_at);
CREATE INDEX IF NOT EXISTS idx_evidence_finding ON evidence_records(finding_id);
CREATE INDEX IF NOT EXISTS idx_reviews_finding ON reviews(finding_id);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")  # 读写并发；WAL 持久化在库文件上
    conn.execute("PRAGMA busy_timeout=10000")
    return conn


def init_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with session(db_path) as conn:
        conn.executescript(SCHEMA)
        # 增量迁移：tasks.params（阶段 2 解析任务的引擎/授权参数）
        try:
            conn.execute("ALTER TABLE tasks ADD COLUMN params TEXT")
        except sqlite3.OperationalError:
            pass  # 列已存在
        # 增量迁移（任务包3）：语义结果结构化载荷与分析版本绑定
        # 旧记录保持 NULL，读取时按既有列兼容解释，不需要数据转换
        for column, ddl in (
                ("progress_detail",
                 "ALTER TABLE tasks ADD COLUMN progress_detail TEXT NOT NULL DEFAULT ''"),
                ("payload", "ALTER TABLE findings ADD COLUMN payload TEXT"),
                ("analysis_run_id",
                 "ALTER TABLE findings ADD COLUMN analysis_run_id TEXT"),
                ("analyzer", "ALTER TABLE findings ADD COLUMN analyzer TEXT"),
                # 任务包5：分析阶段耗时（旧记录为空对象）
                ("timings_json",
                 "ALTER TABLE analysis_runs ADD COLUMN timings_json "
                 "TEXT NOT NULL DEFAULT '{}'"),
        ):
            try:
                conn.execute(ddl)
            except sqlite3.OperationalError:
                pass  # 列已存在
        conn.execute(
            "INSERT INTO meta(key, value) VALUES('schema_version', ?) "
            "ON CONFLICT(key) DO NOTHING",
            (SCHEMA_VERSION,),
        )


@contextmanager
def session(db_path: Path) -> Iterator[sqlite3.Connection]:
    conn = connect(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# meta / 心跳


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO meta(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, value),
    )


def get_meta(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row["value"] if row else None


def worker_heartbeat(conn: sqlite3.Connection, pid: int) -> None:
    set_meta(conn, "worker_heartbeat_at", now_iso())
    set_meta(conn, "worker_pid", str(pid))


def worker_status(conn: sqlite3.Connection) -> dict:
    at = get_meta(conn, "worker_heartbeat_at")
    pid_raw = get_meta(conn, "worker_pid")
    pid = int(pid_raw) if pid_raw and pid_raw.isdigit() else None
    age: float | None = None
    if at:
        try:
            hb = datetime.fromisoformat(at)
            age = (datetime.now(timezone.utc) - hb).total_seconds()
        except ValueError:
            age = None
    return {"last_heartbeat_at": at, "pid": pid, "heartbeat_age_s": age}


# ---------------------------------------------------------------------------
# documents


def _doc_from_row(row: sqlite3.Row | None) -> dict | None:
    return dict(row) if row else None


def insert_document(
    conn: sqlite3.Connection,
    *,
    doc_id: str,
    sha256: str,
    original_name: str,
    storage_rel_path: str,
    page_count: int,
    size_bytes: int,
) -> None:
    conn.execute(
        "INSERT INTO documents(id, sha256, original_name, storage_rel_path, "
        "page_count, size_bytes, status, imported_at) VALUES(?,?,?,?,?,?, 'ready', ?)",
        (doc_id, sha256, original_name, storage_rel_path, page_count, size_bytes, now_iso()),
    )


def get_document(conn: sqlite3.Connection, doc_id: str) -> dict | None:
    return _doc_from_row(
        conn.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
    )


def get_document_by_sha(conn: sqlite3.Connection, sha256: str) -> dict | None:
    return _doc_from_row(
        conn.execute("SELECT * FROM documents WHERE sha256=?", (sha256,)).fetchone()
    )


def list_documents(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute("SELECT * FROM documents ORDER BY imported_at, id").fetchall()
    return [dict(row) for row in rows]


# ---------------------------------------------------------------------------
# parse_runs（阶段 2 · T1）


def insert_parse_run(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    document_id: str,
    engine: str,
    engine_version: str,
    config_hash: str,
    requested_pages: list[int],
    status: str,
    failed_pages: list[int],
    raw_artifact: str,
    ir_artifact: str | None,
    created_at: str,
) -> None:
    conn.execute(
        "INSERT INTO parse_runs(id, document_id, engine, engine_version, config_hash, "
        "requested_pages, status, failed_pages, raw_artifact, ir_artifact, created_at) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        (
            run_id, document_id, engine, engine_version, config_hash,
            json.dumps(requested_pages), status, json.dumps(failed_pages),
            raw_artifact, ir_artifact, created_at,
        ),
    )


def get_parse_run(conn: sqlite3.Connection, run_id: str) -> dict | None:
    row = conn.execute("SELECT * FROM parse_runs WHERE id=?", (run_id,)).fetchone()
    if row is None:
        return None
    record = dict(row)
    record["requested_pages"] = json.loads(record["requested_pages"])
    record["failed_pages"] = json.loads(record["failed_pages"])
    return record


def list_parse_runs(conn: sqlite3.Connection, document_id: str) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM parse_runs WHERE document_id=? ORDER BY created_at, id",
        (document_id,),
    ).fetchall()
    result = []
    for row in rows:
        record = dict(row)
        record["requested_pages"] = json.loads(record["requested_pages"])
        record["failed_pages"] = json.loads(record["failed_pages"])
        result.append(record)
    return result


def find_active_parse_task(conn: sqlite3.Connection, document_id: str,
                           engine: str) -> dict | None:
    """同文档同引擎、仍在排队/运行中的 parse 任务（重复提交守卫）。

    引擎比较用任务请求别名（local/deepseek/mineru，即 params.engine）。
    """
    rows = conn.execute(
        "SELECT * FROM tasks WHERE type='parse' AND status IN ('queued','running') "
        "ORDER BY created_at DESC, id DESC"
    ).fetchall()
    for row in rows:
        task = _task_from_row(row)
        if document_id not in (task.get("document_ids") or []):
            continue
        if (task.get("params") or {}).get("engine", "local") == engine:
            return task
    return None


def latest_valid_parse_run(conn: sqlite3.Connection, document_id: str) -> dict | None:
    """该文档最新的有效解析（completed/partial 且有 IR 产物）。

    「有效」以可加载的 IR 产物为准：最新一次失败运行（无 IR）不会掩盖
    更早的可用结果；失败产物由调用方按需降级处理。
    """
    row = conn.execute(
        "SELECT * FROM parse_runs WHERE document_id=? AND ir_artifact IS NOT NULL "
        "AND status IN ('completed','partial') "
        "ORDER BY created_at DESC, id DESC LIMIT 1",
        (document_id,),
    ).fetchone()
    if row is None:
        return None
    record = dict(row)
    record["requested_pages"] = json.loads(record["requested_pages"])
    record["failed_pages"] = json.loads(record["failed_pages"])
    return record


# ---------------------------------------------------------------------------
# tasks


def _task_from_row(row: sqlite3.Row) -> dict:
    task = dict(row)
    task["document_ids"] = json.loads(row["document_ids"])
    task["params"] = json.loads(row["params"]) if row["params"] else None
    task["result"] = json.loads(row["result"]) if row["result"] else None
    task["cancel_requested"] = bool(row["cancel_requested"])
    return task


def _add_event(
    conn: sqlite3.Connection,
    task_id: str,
    from_status: str | None,
    to_status: str | None,
    detail: str,
) -> None:
    conn.execute(
        "INSERT INTO task_events(task_id, at, from_status, to_status, detail) "
        "VALUES(?,?,?,?,?)",
        (task_id, now_iso(), from_status, to_status, detail),
    )


def create_task(
    conn: sqlite3.Connection,
    *,
    task_id: str,
    type: str,  # noqa: A002 - 与接口契约字段名一致
    document_ids: list[str],
    idempotency_key: str,
    params: dict | None = None,
) -> tuple[dict, bool]:
    """创建任务；幂等键冲突时返回 (已有任务, False)，不产生第二个逻辑任务。"""
    try:
        conn.execute(
            "INSERT INTO tasks(id, type, document_ids, idempotency_key, status, "
            "progress, created_at, params) VALUES(?,?,?,?, 'queued', 0.0, ?, ?)",
            (task_id, type, json.dumps(document_ids), idempotency_key, now_iso(),
             json.dumps(params, ensure_ascii=False) if params is not None else None),
        )
        _add_event(conn, task_id, None, "queued", "任务已创建，排队等待 Worker 领取")
        return _task_from_row(
            conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
        ), True
    except sqlite3.IntegrityError:
        row = conn.execute(
            "SELECT id FROM tasks WHERE idempotency_key=?", (idempotency_key,)
        ).fetchone()
        if row is None:
            raise
        return _task_from_row(
            conn.execute("SELECT * FROM tasks WHERE id=?", (row["id"],)).fetchone()
        ), False


def get_task(
    conn: sqlite3.Connection, task_id: str, *, include_events: bool = False
) -> dict | None:
    row = conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
    if row is None:
        return None
    task = _task_from_row(row)
    if include_events:
        task["events"] = [
            dict(event)
            for event in conn.execute(
                "SELECT at, from_status, to_status, detail FROM task_events "
                "WHERE task_id=? ORDER BY id",
                (task_id,),
            )
        ]
    return task


def list_tasks(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM tasks ORDER BY created_at DESC, id DESC"
    ).fetchall()
    return [_task_from_row(row) for row in rows]


def request_cancel(conn: sqlite3.Connection, task_id: str) -> tuple[str, dict | None]:
    """受理取消：排队任务直接取消；运行任务转入取消中（Worker 下一步停止）。"""
    row = conn.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
    if row is None:
        return "not_found", None
    if row["status"] in TERMINAL_STATUSES:
        return "already_finished", _task_from_row(row)
    if row["status"] == "queued":
        conn.execute(
            "UPDATE tasks SET status='cancelled', finished_at=?, "
            "stop_reason=? WHERE id=? AND status='queued'",
            (now_iso(), "用户取消（排队中，任务未执行）", task_id),
        )
        _add_event(conn, task_id, "queued", "cancelled", "用户取消：排队任务直接标记为 cancelled")
        return "cancelled", get_task(conn, task_id)
    # 运行中任务：界面必须立刻看到"已取消"，不等模型/OCR 请求返回。
    # Worker 之后返回的结果由 complete_task_if_running 丢弃（状态已不是 running）。
    conn.execute(
        "UPDATE tasks SET status='cancelled', cancel_requested=1, finished_at=?, "
        "stop_reason=? WHERE id=? AND status IN ('running','queued')",
        (now_iso(), "用户取消（执行中立即停止，结果不保存）", task_id),
    )
    _add_event(conn, task_id, row["status"], "cancelled",
               "用户取消：立即停止，结果不保存")
    return "cancelled", get_task(conn, task_id)


def is_cancel_requested(conn: sqlite3.Connection, task_id: str) -> bool:
    row = conn.execute(
        "SELECT cancel_requested FROM tasks WHERE id=?", (task_id,)
    ).fetchone()
    return bool(row and row["cancel_requested"])


def claim_next_task(conn: sqlite3.Connection) -> dict | None:
    """原子领取最早的 queued 任务；状态已变化时放弃本轮。"""
    row = conn.execute(
        "SELECT id FROM tasks WHERE status='queued' ORDER BY created_at, id LIMIT 1"
    ).fetchone()
    if row is None:
        return None
    cur = conn.execute(
        "UPDATE tasks SET status='running', started_at=COALESCE(started_at, ?) "
        "WHERE id=? AND status='queued'",
        (now_iso(), row["id"]),
    )
    if cur.rowcount != 1:
        # 状态已变化（例如排队中被取消），放弃本轮领取
        return None
    _add_event(conn, row["id"], "queued", "running", "Worker 已领取任务，开始执行")
    return get_task(conn, row["id"])


def set_task_progress(
    conn: sqlite3.Connection, task_id: str, progress: float, detail: str = ""
) -> None:
    conn.execute(
        "UPDATE tasks SET progress=?, progress_detail=? WHERE id=?",
        (max(0.0, min(100.0, progress)), (detail or "")[:200], task_id),
    )
    if detail:
        _add_event(conn, task_id, None, None, detail)


def finish_task(
    conn: sqlite3.Connection,
    task_id: str,
    *,
    status: str,
    stop_reason: str | None = None,
    result: dict | None = None,
) -> dict | None:
    row = conn.execute("SELECT status FROM tasks WHERE id=?", (task_id,)).fetchone()
    if row is None:
        return None
    conn.execute(
        "UPDATE tasks SET status=?, finished_at=?, stop_reason=COALESCE(?, stop_reason), "
        "result=COALESCE(?, result), progress=CASE WHEN ? IN "
        "('completed','partial','needs_human') "
        "THEN 100.0 ELSE progress END WHERE id=?",
        (
            status,
            now_iso(),
            stop_reason,
            json.dumps(result, ensure_ascii=False) if result is not None else None,
            status,
            task_id,
        ),
    )
    _add_event(conn, task_id, row["status"], status, stop_reason or f"任务结束：{status}")
    return get_task(conn, task_id)


def complete_task_if_running(
    conn: sqlite3.Connection, task_id: str, *, result: dict,
    status: str = "completed",
) -> dict | None:
    """仅在未收到取消请求时把 running 任务收尾为 completed。

    若完成与取消请求竞争（cancel_requested=1 或状态已被并发改写），
    一律按取消收尾并保留可解释的原因——已请求取消的任务不得被标成 completed。
    返回收尾后的最终任务。
    """
    row = conn.execute(
        "SELECT status, cancel_requested FROM tasks WHERE id=?", (task_id,)
    ).fetchone()
    if row is None:
        return None
    if row["status"] != "running":
        return get_task(conn, task_id)
    if row["cancel_requested"]:
        conn.execute(
            "UPDATE tasks SET status='cancelled', finished_at=?, stop_reason=? WHERE id=?",
            (now_iso(), "用户取消：任务执行中被取消，未完成（不标记成功）", task_id),
        )
        _add_event(
            conn, task_id, "running", "cancelled",
            "完成与取消请求冲突：按取消收尾，未标记成功",
        )
        return get_task(conn, task_id)
    cur = conn.execute(
        "UPDATE tasks SET status=?, finished_at=?, result=?, progress=100.0 "
        "WHERE id=? AND status='running' AND cancel_requested=0",
        (status, now_iso(), json.dumps(result, ensure_ascii=False), task_id),
    )
    if cur.rowcount != 1:
        return get_task(conn, task_id)
    _add_event(conn, task_id, "running", status, f"任务结束：{status}")
    return get_task(conn, task_id)


def mark_interrupted_tasks(conn: sqlite3.Connection) -> list[dict]:
    """Worker 启动检查：上次未正常结束（running）的任务映射为 failed 并记录中断原因。

    这是阶段 1 的最小恢复动作，不声称实现了阶段 6 的完整 Checkpoint 恢复。
    """
    rows = conn.execute("SELECT id FROM tasks WHERE status='running'").fetchall()
    marked: list[dict] = []
    for row in rows:
        conn.execute(
            "UPDATE tasks SET status='failed', finished_at=?, stop_reason=? "
            "WHERE id=? AND status='running'",
            (
                now_iso(),
                "任务中断：Worker 启动检查发现上次运行未正常结束（进程中断，非完成）",
                row["id"],
            ),
        )
        _add_event(
            conn,
            row["id"],
            "running",
            "failed",
            "Worker 启动检查：上次运行未正常结束，标记为 failed（interrupted）",
        )
        task = get_task(conn, row["id"])
        if task:
            marked.append(task)
    return marked
