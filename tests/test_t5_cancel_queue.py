"""任务包 5 · P0 取消/队列真实验证（指令 C 必做复现）。

场景：第一个任务被"不返回的模型请求"占住 → 用户取消 → 旧任务必须真实
停止/隔离（不写任何结果）且 Worker 槽位立即释放 → 第二个任务能开始并完成。
仅断言状态字段 cancelled 不算通过：必须验证第二个任务真的执行完成、
旧任务无迟到写入。
"""

from __future__ import annotations

import json
import threading
import time

import pytest

from ocr_agent import config, db


@pytest.fixture()
def two_docs(data_env):
    """两个已导入文档（不解析，ask/analyze 均不依赖云端）。"""
    import hashlib

    import pymupdf

    from conftest import NATIVE_PDF

    ids = []
    for seq, path in enumerate((NATIVE_PDF, NATIVE_PDF)):
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        rel = f"documents/{seq}-{sha}.pdf"
        target = config.data_dir() / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            page_count = pdf.page_count
        doc_id = f"doc-cancel-{seq}"
        with db.session(config.db_path()) as conn:
            db.insert_document(conn, doc_id=doc_id, sha256=f"{sha}{seq}",
                               original_name=path.name, storage_rel_path=rel,
                               page_count=page_count, size_bytes=len(data))
        ids.append(doc_id)
    return ids


def test_cancel_releases_worker_and_second_task_runs(data_env, two_docs,
                                                     monkeypatch):
    """阻塞解析 → 取消 → Worker 槽位释放 → 第二个任务真的执行完成。"""
    from ocr_agent.parsing import runner as parsing_runner
    from ocr_agent.worker import __main__ as worker_mod

    doc_a, doc_b = two_docs
    cancel_flag = threading.Event()
    entered = threading.Event()

    def _blocking_parse_pdf(document_id, *args, **kwargs):
        """模拟"不返回的云端请求"：直到收到取消标记才返回。"""
        cancel_cb = kwargs.get("cancel_callback")
        entered.set()
        deadline = time.perf_counter() + 20.0
        while time.perf_counter() < deadline:
            if cancel_cb is not None and cancel_cb():
                cancel_flag.set()
                raise parsing_runner.ParsingError(
                    "CANCELLED", "用户取消：解析已停止（无结果写入）")
            time.sleep(0.05)
        raise parsing_runner.ParsingError("CLOUD_TIMEOUT", "模拟请求一直未返回")

    monkeypatch.setattr(parsing_runner, "parse_pdf", _blocking_parse_pdf)

    task_a = {"id": "task-blk", "type": "parse",
              "document_ids": [doc_a], "params": {"engine": "deepseek"}}
    task_b = {"id": "task-second", "type": "ask",
              "document_ids": [doc_b],
              "params": {"question": "合同总价款是多少？"}}

    with db.session(config.db_path()) as conn:
        db.create_task(conn, task_id="task-blk", type="parse",
                       document_ids=[doc_a], idempotency_key="k-blk",
                       params={"engine": "deepseek"})
        db.create_task(conn, task_id="task-second", type="ask",
                       document_ids=[doc_b], idempotency_key="k-second",
                       params={"question": "合同总价款是多少？"})
        conn.execute("UPDATE tasks SET status='running' WHERE id='task-blk'")
        conn.execute("UPDATE tasks SET status='running' WHERE id='task-second'")

    # 模拟用户在任务 A 运行中点击取消（阻塞期间到达）
    def _cancel_when_entered() -> None:
        assert entered.wait(10), "被阻塞的解析应已进入执行"
        time.sleep(0.2)
        with db.session(config.db_path()) as conn:
            db.request_cancel(conn, "task-blk")

    threading.Thread(target=_cancel_when_entered, daemon=True).start()

    started = time.perf_counter()
    status_a, result_a, reason_a = worker_mod._run_parse_task(task_a)
    release_s = time.perf_counter() - started

    assert status_a == "cancelled", reason_a
    assert cancel_flag.is_set(), "取消信号应真实传播到阻塞的模型请求"
    assert release_s < 5.0, f"取消后 Worker 槽位应立即释放，实际阻塞 {release_s:.1f}s"
    assert result_a is None, "已取消的解析不得产生结果"

    # 槽位已释放：第二个任务立即执行并完成（不排队、不被旧请求卡住）
    status_b, result_b, reason_b = worker_mod._run_ask_task(task_b)
    assert status_b in ("completed", "partial"), reason_b
    assert result_b is not None and result_b.get("answer"), \
        "第二个任务应真实执行并产出结果"

    with db.session(config.db_path()) as conn:
        row_a = db.get_task(conn, "task-blk")
        assert row_a["status"] == "cancelled"
        assert row_a["result"] is None, "旧任务无迟到写入"


def test_cancelled_parse_writes_no_run_row(data_env, two_docs, monkeypatch):
    """取消的解析不得在 parse_runs 留下半成品记录（迟到写入防护）。"""
    from ocr_agent.parsing import runner as parsing_runner
    from ocr_agent.worker import __main__ as worker_mod

    doc_a = two_docs[0]

    def _cancel_immediately(document_id, *args, **kwargs):
        cancel_cb = kwargs.get("cancel_callback")
        assert cancel_cb is not None and cancel_cb(), "取消标记应已就位"
        raise parsing_runner.ParsingError("CANCELLED", "用户取消")

    monkeypatch.setattr(parsing_runner, "parse_pdf", _cancel_immediately)
    task = {"id": "task-blk2", "type": "parse",
            "document_ids": [doc_a], "params": {"engine": "deepseek"}}
    with db.session(config.db_path()) as conn:
        db.create_task(conn, task_id="task-blk2", type="parse",
                       document_ids=[doc_a], idempotency_key="k-blk2",
                       params={"engine": "deepseek"})
        conn.execute("UPDATE tasks SET status='running' WHERE id='task-blk2'")
        db.request_cancel(conn, "task-blk2")

    status, result, _reason = worker_mod._run_parse_task(task)
    assert status == "cancelled"
    with db.session(config.db_path()) as conn:
        rows = conn.execute(
            "SELECT COUNT(*) AS c FROM parse_runs WHERE document_id=?",
            (doc_a,)).fetchone()
        assert rows["c"] == 0, "取消的解析不得写入 parse_runs 记录"
