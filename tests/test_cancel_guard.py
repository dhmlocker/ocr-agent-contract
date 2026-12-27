"""取消/完成一致性守卫的回归测试。

背景缺陷：Worker 在收到取消请求后仍可能把任务标记为 completed。
修复：db.complete_task_if_running 带取消守卫收尾；本文件验证
- db 层守卫的三种情形（正常完成 / 有待响应取消 / 已终态）；
- worker 收尾边界注入：取消请求落在最后一次循环检查之后，仍不得标 completed。
"""

from __future__ import annotations

import pytest

from ocr_agent import config, db


@pytest.fixture()
def db_file(tmp_path):
    p = tmp_path / "t.db"
    db.init_db(p)
    return p


def _make_running(db_file, *, cancel_requested: bool = False) -> None:
    with db.session(db_file) as conn:
        db.create_task(conn, task_id="task-x", type="mock", document_ids=[],
                       idempotency_key="k1")
        conn.execute(
            "UPDATE tasks SET status='running', started_at=? WHERE id='task-x'",
            (db.now_iso(),),
        )
        if cancel_requested:
            conn.execute("UPDATE tasks SET cancel_requested=1 WHERE id='task-x'")


def test_complete_normal(db_file):
    _make_running(db_file)
    with db.session(db_file) as conn:
        final = db.complete_task_if_running(conn, "task-x", result={"ok": 1})
    assert final is not None and final["status"] == "completed"
    assert final["result"] == {"ok": 1}
    with db.session(db_file) as conn:
        task = db.get_task(conn, "task-x", include_events=True)
    assert any(e["to_status"] == "completed" for e in task["events"])


def test_complete_with_pending_cancel_becomes_cancelled(db_file):
    _make_running(db_file, cancel_requested=True)
    with db.session(db_file) as conn:
        final = db.complete_task_if_running(conn, "task-x", result={"ok": 1})
    assert final is not None and final["status"] == "cancelled"
    assert final["result"] is None
    assert "取消" in (final["stop_reason"] or "")
    with db.session(db_file) as conn:
        task = db.get_task(conn, "task-x", include_events=True)
    assert any("未标记成功" in e["detail"] for e in task["events"]), \
        "完成与取消冲突时应记录可解释的事件"


def test_complete_after_terminal_is_noop(db_file):
    _make_running(db_file)
    with db.session(db_file) as conn:
        conn.execute(
            "UPDATE tasks SET status='cancelled', finished_at=? WHERE id='task-x'",
            (db.now_iso(),),
        )
    with db.session(db_file) as conn:
        final = db.complete_task_if_running(conn, "task-x", result={"ok": 1})
    assert final is not None and final["status"] == "cancelled"
    assert final["result"] is None


def test_worker_mock_honors_cancel_at_completion_boundary(tmp_path, monkeypatch):
    """收尾边界注入：取消请求在循环最后一次取消检查之后落库，仍不得标 completed。"""
    from ocr_agent.worker import __main__ as worker_main

    monkeypatch.setenv("OCR_AGENT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(config, "MOCK_TASK_STEPS", 2)
    monkeypatch.setattr(config, "MOCK_TASK_STEP_INTERVAL_S", 0.02)
    # 让循环内的取消检查失效，模拟"取消恰好发生在最后一次检查之后"
    monkeypatch.setattr(db, "is_cancel_requested", lambda conn, task_id: False)

    db_file = config.db_path()
    db.init_db(db_file)
    _make_running(db_file, cancel_requested=True)

    status = worker_main.run_mock_task({"id": "task-x", "document_ids": []})
    assert status == "cancelled"

    with db.session(db_file) as conn:
        task = db.get_task(conn, "task-x")
    assert task["status"] == "cancelled"
    assert task["result"] is None
    assert "取消" in (task["stop_reason"] or "")
