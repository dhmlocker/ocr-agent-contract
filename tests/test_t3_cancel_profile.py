"""任务包3 定向修复：取消语义、迟到结果、快速档位与精简展示（离线）。

只覆盖本轮改动：
- 取消后不再发新请求，且 worker 不保存结果、不回报成功；
- 迟到结果（取消与完成竞争）不会写成成功结果；
- 默认"快速档"把核心主题合并为一次调用；
- 主界面不展示模型统计（技术细节进高级详情）。
"""

from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path

import pymupdf
import pytest

from conftest import data_env  # noqa: F401 - pytest 夹具
from ocr_agent import config, db
from ocr_agent.agent.llm import LlmReply
from ocr_agent.analysis.engine import AnalyzeOptions, analyze_nodes
from ocr_agent.analysis.llm_extract import (
    build_analysis_consent,
    describe_analysis_llm_call,
)
from ocr_agent.analysis.store import get_findings
from ocr_agent.parsing import parse_pdf
from ocr_agent.worker.__main__ import _run_analyze_task

CROSSPAGE = Path(__file__).resolve().parent / "fixtures" / "t2_crosspage_analysis.pdf"


class SlowLlm:
    """模拟真实客户端：等待期间轮询取消标记，取消后立刻中断（不睡满）。"""

    supports_cancel = True

    def __init__(self, delay: float = 5.0) -> None:
        self.delay = delay
        self.calls = 0
        self.model_id = "slow-model"

    def chat(self, messages: list[dict], temperature: float = 0.2,
             cancel_check=None) -> LlmReply:
        from ocr_agent.agent.llm import LlmError

        self.calls += 1
        waited = 0.0
        while waited < self.delay:
            if cancel_check is not None and cancel_check():
                raise LlmError("LLM_CANCELLED", "用户取消，已中断模型请求")
            time.sleep(0.05)
            waited += 0.05
        return LlmReply(content='{"items": []}', model=self.model_id,
                        elapsed_s=waited, total_tokens=1)


class InstantLlm:
    def __init__(self, items: list[dict]) -> None:
        self.items = items
        self.calls = 0
        self.model_id = "instant-model"

    def chat(self, messages: list[dict], temperature: float = 0.2) -> LlmReply:
        self.calls += 1
        import json

        return LlmReply(content=json.dumps({"items": self.items},
                                           ensure_ascii=False),
                        model=self.model_id, elapsed_s=0.0, total_tokens=1)


def _seed(doc_id: str = "doc-cancel") -> tuple[str, str]:
    data = CROSSPAGE.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    rel = f"documents/{sha}.pdf"
    target = config.data_dir() / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        page_count = pdf.page_count
    with db.session(config.db_path()) as conn:
        db.insert_document(conn, doc_id=doc_id, sha256=sha,
                           original_name=CROSSPAGE.name,
                           storage_rel_path=rel, page_count=page_count,
                           size_bytes=len(data))
    run = parse_pdf(doc_id)
    return doc_id, run.id


def _nodes(run_id: str) -> list[dict]:
    from ocr_agent.parsing.runner import load_ir

    ir = load_ir(run_id)
    sources = {source.id: source for source in ir.sources}
    return [{**node.model_dump(), "page": sources[node.source_ids[0]].page,
             "precision": sources[node.source_ids[0]].precision}
            for node in ir.nodes]


def _consent(doc_id: str, run_id: str) -> dict:
    info = describe_analysis_llm_call(document_name="样本", parse_run_id=run_id,
                                      document_id=doc_id)
    return build_analysis_consent(info)


# ------------------------------------------------------------------ 取消语义


def test_cancel_stops_remaining_calls_and_saves_nothing(data_env):  # noqa: F811
    doc_id, run_id = _seed("doc-cancel1")
    client = SlowLlm(delay=5.0)
    cancelled = threading.Event()

    def _cancel_check() -> bool:
        return cancelled.is_set()

    def _watch() -> None:
        time.sleep(0.25)
        cancelled.set()

    threading.Thread(target=_watch, daemon=True).start()
    started = time.perf_counter()
    status, result, reason = _run_analyze_task(
        {"id": "task-cancel1", "document_ids": [doc_id],
         "params": {"analyze_engine": "llm", "analyze_profile": "full",
                    "analysis_llm_consent": _consent(doc_id, run_id)}},
        cancel_check=_cancel_check, llm_client=client)
    elapsed = time.perf_counter() - started

    assert status == "cancelled"
    assert result is None, "取消后不得回报成功结果"
    assert "取消" in (reason or "")
    assert elapsed < 1.5, "取消应立即返回，不等待模型请求结束"
    with db.session(config.db_path()) as conn:
        assert get_findings(conn, doc_id) == [], "取消的分析不得写入结论"
        runs = conn.execute("SELECT COUNT(*) c FROM analysis_runs WHERE document_id=?",
                            (doc_id,)).fetchone()["c"]
    assert runs == 0, "取消的分析不得留下分析版本"


def test_quick_profile_uses_single_call(data_env):  # noqa: F811
    doc_id, run_id = _seed("doc-quick")
    client = InstantLlm([{
        "key": "party:甲方", "category": "basic", "display_name": "甲方",
        "value": "星河测试科技有限公司", "status": "supported",
        "evidence": [{"node_id": "n-0002", "page_number": 1,
                      "quote": "甲方（委托方）：星河测试科技有限公司"}],
        "structured": {}, "refs": [], "notes": []}])
    nodes = _nodes(run_id)
    result = analyze_nodes(doc_id, run_id, nodes,
                           options=AnalyzeOptions(mode="llm",
                                                  consent=_consent(doc_id, run_id),
                                                  profile="quick"),
                           llm_client=client)
    assert client.calls == 1, "快速档应把核心主题合并为一次调用"
    assert result.coverage.groups_total == 1
    assert result.usage.sent_chars <= 3600, "快速档单次请求应受字符上限约束"
    assert any(item.key.startswith("party") for item in result.items)


def test_full_profile_keeps_extra_topics(data_env):  # noqa: F811
    doc_id, run_id = _seed("doc-full")
    client = InstantLlm([])
    nodes = _nodes(run_id)
    result = analyze_nodes(doc_id, run_id, nodes,
                           options=AnalyzeOptions(mode="llm",
                                                  consent=_consent(doc_id, run_id),
                                                  profile="full"),
                           llm_client=client)
    assert client.calls > 1, "全量档应保留多个主题"
    assert result.coverage.groups_total > 1


def test_late_result_after_cancel_is_not_success(data_env):  # noqa: F811
    """完成与取消竞争：先请求取消，迟到的成功结果必须写成 cancelled。"""
    with db.session(config.db_path()) as conn:
        db.insert_document(conn, doc_id="doc-race", sha256="f" * 64,
                           original_name="race.pdf",
                           storage_rel_path="documents/race.pdf",
                           page_count=1, size_bytes=10)
        db.create_task(conn, task_id="task-race", type="analyze",
                       document_ids=["doc-race"], idempotency_key="race-key",
                       params={})
        conn.execute("UPDATE tasks SET status='running', progress=50 "
                     "WHERE id='task-race'")
        db.request_cancel(conn, "task-race")
        # 生产路径：成功/部分成功必须走"取消优先"的原子收尾
        db.complete_task_if_running(
            conn, "task-race",
            result={"type": "analyze", "findings_count": 3},
            status="completed")
        row = conn.execute("SELECT status, result FROM tasks WHERE id='task-race'").fetchone()
    assert row["status"] == "cancelled", "取消后的迟到完成不得写成 completed"
    assert row["result"] is None, "迟到结果不得保留"


# ------------------------------------------------------------------ 展示精简


def test_main_page_hides_model_stats():
    from ocr_agent.gui.rendering import analysis_block_html

    findings = [{
        "kind": "field", "field_name": "party:甲方", "value": "测试公司",
        "semantic_status": "supported", "payload": {
            "key": "party:甲方", "category": "basic", "display_name": "甲方",
            "value": "测试公司", "structured": {}, "status": "supported",
            "notes": []},
        "evidence_records": [{"page_number": 1, "quote": "甲方：测试公司",
                              "source_ids": ["n-1"]}]}]
    run_info = {"mode": "llm", "analyzer": "spark-x2.6",
                "coverage_json": {"pages_total": 3,
                                  "pages_with_candidates": [0, 1, 2],
                                  "nodes_in_candidates": 9, "nodes_total": 9,
                                  "groups_analyzed": 1, "groups_total": 1},
                "usage_json": {"calls": 1, "total_tokens": 1000},
                "warnings_json": [], "error": None}
    compact = analysis_block_html(findings, run_info, verbose=False)
    assert "模型调用" not in compact and "覆盖 " not in compact
    assert "测试公司" in compact
    # 任务包5：条目整条可点击定位（不再重复"查看原文"链接文字）
    assert "evidence-page:" in compact
    detailed = analysis_block_html(findings, run_info, verbose=True)
    assert "模型调用" in detailed and "覆盖 " in detailed

# ------------------------------------------------------------------ 界面状态机


def _ui_stub(qapp):
    from PySide6.QtWidgets import QLabel, QTextBrowser

    from ocr_agent.gui.app import MainWindow

    window = MainWindow.__new__(MainWindow)
    window.analysis_view = QTextBrowser()
    window.result_view = QTextBrowser()
    window.analysis_state_label = QLabel()
    window._analysis_state = "idle"
    window._analysis_scope = None
    window._analysis_run_summary = None
    window._analysis_tasks_seen = set()
    window._current_document_id = "doc-ui"
    window._documents = [{"id": "doc-ui", "original_name": "合同.pdf"}]
    window._tasks = []

    class _Compare:
        def current_result(self):
            return {}

    window.compare = _Compare()
    return window


@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PySide6")
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


def test_cancel_state_reaches_ui(qapp):  # noqa: ARG001
    """取消后界面必须离开"正在取消"，不能被"已处理过"的标记挡住。"""
    from ocr_agent.gui.app import MainWindow

    window = _ui_stub(qapp)
    window._tasks = [{"id": "t-cancel", "type": "analyze", "status": "running",
                      "document_ids": ["doc-ui"], "progress": 65,
                      "progress_detail": "已完成 2/6 个主题",
                      "result": None}]
    MainWindow._update_analysis_state(window)
    text = window.analysis_state_label.text()
    assert "2/6" in text, "运行中要显示阶段进度"
    assert "等待模型返回…已等待" not in text, "不再输出重复的心跳文案"

    window._set_analysis_state("cancelling")
    window._tasks[0].update({"status": "cancelled", "cancel_requested": 1})
    MainWindow._update_analysis_state(window)
    text = window.analysis_state_label.text()
    assert window._analysis_state == "cancelled"
    assert "正在取消" not in text, "取消完成后不得停留在「正在取消」"
    assert "已取消" in text
    assert "已取消" in window.analysis_view.toPlainText()


def test_running_placeholder_clears_old_results(qapp):  # noqa: ARG001
    from ocr_agent.gui.app import MainWindow

    window = _ui_stub(qapp)
    window.analysis_view.setHtml("<p>旧结果：金额 100 元</p>")
    MainWindow._show_analysis_placeholder(window, "running")
    text = window.analysis_view.toPlainText()
    assert "旧结果" not in text and "正在分析" in text

def test_worker_reads_cancel_flag_without_explicit_callback(data_env):  # noqa: F811
    """生产路径回归：主循环没传 cancel_check 时，也必须按数据库取消标记立即停止。

    这正是用户桌面遇到的"任务已取消但 Worker 还在跑、后续任务排队"的根因：
    analyze 任务此前从不检查取消标记，取消只改了状态，Worker 继续把请求跑完。
    """
    doc_id, run_id = _seed("doc-cancel-db")
    with db.session(config.db_path()) as conn:
        db.create_task(conn, task_id="task-cancel-db", type="analyze",
                       document_ids=[doc_id], idempotency_key="cancel-db-key",
                       params={"analyze_engine": "llm",
                               "analyze_profile": "full",
                               "analysis_llm_consent": _consent(doc_id, run_id)})
        conn.execute("UPDATE tasks SET status='running' WHERE id='task-cancel-db'")

    client = SlowLlm(delay=5.0)

    def _cancel_via_db() -> None:
        time.sleep(0.3)
        with db.session(config.db_path()) as conn:
            db.request_cancel(conn, "task-cancel-db")

    threading.Thread(target=_cancel_via_db, daemon=True).start()
    started = time.perf_counter()
    status, result, reason = _run_analyze_task(
        {"id": "task-cancel-db", "document_ids": [doc_id],
         "params": {"analyze_engine": "llm", "analyze_profile": "full",
                    "analysis_llm_consent": _consent(doc_id, run_id)}},
        llm_client=client)  # 故意不传 cancel_check
    elapsed = time.perf_counter() - started

    assert status == "cancelled", "数据库已标记取消时不得继续完成分析"
    assert result is None
    assert elapsed < 2.5, f"取消后应尽快退出，实际 {elapsed:.2f}s"
    with db.session(config.db_path()) as conn:
        assert get_findings(conn, doc_id) == [], "取消的分析不得写入结论"
