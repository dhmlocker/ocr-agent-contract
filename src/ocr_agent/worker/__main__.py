"""Worker 进程入口：``python -m ocr_agent.worker``。

职责（阶段 1）：
- 每 2 秒向 SQLite meta 写入心跳（API 的 /health 据此判定 Worker 就绪）；
- 原子领取 queued 任务，同一时刻只运行一个耗时任务；
- 模拟任务（mock）分步推进进度；每步检查取消请求与停止信号；
- 启动时把上次未正常结束（running）的任务标记为 failed 并记录中断原因；
- 可选 ``OCR_AGENT_PARENT_PID`` 看门狗；``worker.stop`` 信号文件触发正常退出。
"""

from __future__ import annotations

import os
import sys
import threading
import time

from ocr_agent import config, db


def _conn():
    return db.session(config.db_path())


def _stop_requested() -> bool:
    return config.worker_stop_file().is_file()


def run_mock_task(task: dict) -> str:
    """阶段 1 模拟耗时任务：分步推进进度，可被取消/停止，不伪装成功。"""
    task_id = task["id"]
    steps = config.MOCK_TASK_STEPS
    with _conn() as conn:
        db.set_task_progress(conn, task_id, 0.0, "模拟任务开始")
    for step in range(1, steps + 1):
        with _conn() as conn:
            if db.is_cancel_requested(conn, task_id):
                db.finish_task(
                    conn, task_id,
                    status="cancelled",
                    stop_reason="用户取消：任务执行中被取消，未完成（不标记成功）",
                )
                return "cancelled"
        if _stop_requested():
            with _conn() as conn:
                db.finish_task(
                    conn, task_id,
                    status="cancelled",
                    stop_reason="Worker 收到停止信号退出，任务未完成",
                )
            return "cancelled"
        time.sleep(config.MOCK_TASK_STEP_INTERVAL_S)
        with _conn() as conn:
            db.set_task_progress(
                conn, task_id, round(step / steps * 100, 1), f"模拟步骤 {step}/{steps}"
            )
    with _conn() as conn:
        if _stop_requested():
            db.finish_task(
                conn, task_id,
                status="cancelled",
                stop_reason="Worker 收到停止信号退出，任务未完成",
            )
            return "cancelled"
        # 收尾带取消守卫：完成与取消竞争时按取消收尾，不把已取消任务标成 completed
        final = db.complete_task_if_running(
            conn, task_id,
            result={
                "type": "mock",
                "steps": steps,
                "document_ids": task["document_ids"],
                "note": "阶段 1 模拟任务：无真实 OCR/合同分析处理",
            },
        )
    return final["status"] if final else "failed"


def _run_parse_task(task: dict) -> tuple[str, dict | None, str | None]:
    """执行 parse 任务（本地 OCR / DeepSeek-OCR 云端）。

    授权采用双层校验：任务随带的授权记录在此与解析入口各校验一次，
    缺失/不匹配 → 任务失败（CLOUD_CONSENT_DENIED），零网络请求。
    """
    import json as _json

    from ocr_agent.parsing.cloud.consent import validate_task_consent
    from ocr_agent.parsing.runner import ParsingError, parse_pdf

    params = task.get("params") or {}
    document_ids = task.get("document_ids") or []
    engine = params.get("engine", "local")
    consent = params.get("consent")

    if len(document_ids) != 1:
        return "failed", None, "parse 任务必须且只能指定一个文档"

    def consent_callback(info):
        problems = validate_task_consent(consent, provider=info.provider,
                                         pages_count=info.pages_count)
        return not problems

    def cancel_callback() -> bool:
        with _conn() as conn:
            return db.is_cancel_requested(conn, task["id"])

    with _conn() as conn:
        db.set_task_progress(conn, task["id"], 30.0,
                             f"解析任务执行中（engine={engine}）")
    try:
        run = parse_pdf(document_ids[0], engine=engine,
                        consent_callback=consent_callback,
                        cancel_callback=cancel_callback)
    except ParsingError as exc:
        if exc.code == "CANCELLED":
            with _conn() as conn:
                db.finish_task(conn, task["id"], status="cancelled",
                               stop_reason="用户取消（云端解析已中止）")
            return "cancelled", None, None
        return "failed", None, f"{exc.code}: {exc.message}"
    except Exception as exc:  # 解析器意外异常：任务失败并保留原因
        return "failed", None, f"解析异常 {type(exc).__name__}: {exc}"

    result = {
        "type": "parse",
        "document_id": document_ids[0],
        "parse_run_id": run.id,
        "parse_status": run.status,
        "engine": run.engine,
        "engine_version": run.engine_version,
        "page_statuses": run.page_statuses,
        "failed_pages": run.failed_pages,
        "error": run.error,
    }
    try:
        from ocr_agent.parsing.runner import parse_result_payload

        # 逐页预览/表格等 IR 摘要与 API「文档自动加载」共用同一拼装逻辑
        summarized = parse_result_payload(run.id, error=run.error)
        result.update({
            "page_statuses": summarized["page_statuses"],
            "pages": summarized.get("pages", {}),
            "tables": summarized.get("tables", []),
        })
    except Exception as exc:  # 摘要失败不影响任务结果，但要留下线索
        result["summary_error"] = f"{type(exc).__name__}: {exc}"
    status_map = {"completed": "completed", "partial": "partial", "failed": "failed"}
    return status_map[run.status], result, None


def _finish(task_id: str, status: str, result: dict | None,
            stop_reason: str | None) -> None:
    """收尾任务：成功/部分成功也必须走"取消优先"的原子收尾。"""
    with _conn() as conn:
        if status in ("completed", "partial") and result is not None:
            final = db.complete_task_if_running(conn, task_id, result=result,
                                                status=status)
            if final is not None and final["status"] == "cancelled":
                return  # 已取消：不保留成功结果
            return
        db.finish_task(conn, task_id, status=status, result=result,
                       stop_reason=stop_reason)


def _set_progress(task_id: str, pct: float, detail: str) -> None:
    """写入任务进度；失败不影响任务执行。"""
    try:
        with _conn() as conn:
            db.set_task_progress(conn, task_id, max(0.0, min(100.0, pct)), detail)
    except Exception:
        pass

def _run_analyze_task(task: dict, *, cancel_check=None,
                      llm_client=None) -> tuple[str, dict | None, str | None]:
    """执行 analyze 任务：全合同语义抽取（规则 + 可选的授权大模型）。

    - 输入：该文档最新一次有 IR 的 ParseRun（整份文档，不限首页）；
    - 外发：只有随任务携带、且与本次文档/ParseRun 绑定的分析授权才允许调用模型；
      Worker 再次校验（API 是第一道闸），fail-closed，未授权则不产生网络请求；
    - 未授权/预算耗尽/模型失败：保留规则结果，结果里如实标注模式与原因。
    """
    from ocr_agent.analysis.engine import AnalyzeOptions, analyze_from_ir
    from ocr_agent.analysis.llm_extract import validate_analysis_llm_consent
    from ocr_agent.analysis.store import save_analysis_result
    from ocr_agent.parsing.runner import load_ir

    if cancel_check is None:
        # 默认从数据库读取取消标记（调用方漏传时也必须能取消）
        def cancel_check() -> bool:
            try:
                with _conn() as cancel_conn:
                    return db.is_cancel_requested(cancel_conn, task["id"])
            except Exception:
                return False

    document_ids = task.get("document_ids") or []
    if len(document_ids) != 1:
        return "failed", None, "analyze 任务必须且只能指定一个文档"
    document_id = document_ids[0]
    if cancel_check is not None and cancel_check():
        return "cancelled", None, "用户取消"
    _set_progress(task["id"], 10, "正在准备分析")
    with _conn() as conn:
        # 与 API 授权校验使用同一口径的"最新有效解析"（completed/partial + 有 IR）
        run_row = db.latest_valid_parse_run(conn, document_id)
    if run_row is None:
        return "failed", None, "文档尚未解析，请先执行「开始解析」再进行合同分析"
    _set_progress(task["id"], 25, "正在读取解析结果")
    ir = load_ir(run_row["id"])

    params = task.get("params") or {}
    profile = str(params.get("analyze_profile") or "quick")
    if profile not in ("quick", "full"):
        profile = "quick"
    mode = str(params.get("analyze_engine") or "auto")
    if mode not in ("auto", "rule", "llm"):
        mode = "auto"
    consent = params.get("analysis_llm_consent")
    warnings: list[str] = []
    if mode in ("auto", "llm") and consent is not None:
        problems = validate_analysis_llm_consent(
            consent, document_id=document_id, parse_run_id=ir.parse_run_id)
        if problems:
            if mode == "llm":
                return "failed", None, (
                    "合同分析外发授权无效（Worker 复核）：" + "；".join(problems))
            warnings.append("外发授权无效，已回退规则抽取：" + "；".join(problems))
            consent = None
    if mode == "llm" and consent is None:
        return "failed", None, (
            "未授权大模型外发，无法执行语义抽取。可在分析时选择"
            "「仅规则分析」或重新授权")
    if consent is None and mode == "auto":
        mode = "rule"

    _set_progress(task["id"], 45, "正在构建全合同候选条款")
    options = AnalyzeOptions(mode=mode, consent=consent, profile=profile)
    _set_progress(task["id"], 55, "正在抽取字段与条款语义")
    stage = {"done": -1, "total": -1}

    def _on_group_progress(done: int, total: int) -> None:
        # 只在主题阶段变化时写一次，不再每 3 秒重复「等待模型返回」
        if done == stage["done"] and total == stage["total"]:
            return
        stage["done"], stage["total"] = done, total
        _set_progress(task["id"], 55 + 35 * done / max(total, 1),
                      f"已完成 {done}/{total} 个主题")

    if mode != "rule" and consent is not None:
        # 深度分析：进入模型阶段时给一条固定提示；进度由主题完成事件推进
        _set_progress(task["id"], 58, "深度分析：正在等待模型返回（可点取消）")
    result = analyze_from_ir(document_id, ir.parse_run_id, ir,
                            options=options, llm_client=llm_client,
                            cancel_check=cancel_check,
                            progress=_on_group_progress)
    if result.cancelled or (cancel_check is not None and cancel_check()):
        # 取消后不得保存任何结果，也不得向界面回报成功
        return "cancelled", None, "用户取消（本次分析结果未保存）"
    if warnings:
        result.warnings.extend(warnings)
    _set_progress(task["id"], 85, "正在校验证据")
    analyzed_pages = sorted({page.index for page in ir.pages})
    with _conn() as conn:
        fc, ec = save_analysis_result(conn, result)
    _set_progress(task["id"], 95, "保存完成")
    payload = {
        "type": "analyze",
        "document_id": document_id,
        "parse_run_id": ir.parse_run_id,
        "analysis_run_id": result.analysis_run_id,
        "analyze_mode": result.mode,
        "analyze_profile": result.profile,
        "analyzer": result.analyzer,
        "findings_count": fc,
        "evidence_count": ec,
        "status_counts": result.counts(),
        "payments": result.payments(),
        "payment_table": result.payment_table(),
        "coverage": result.coverage.model_dump(),
        "usage": result.usage.model_dump(),
        "timings": result.timings,
        "warnings": result.warnings[:20],
        "errors": result.errors[:20],
        "analyzed_pages": analyzed_pages,
        "analyzed_page_count": len(analyzed_pages),
        "document_page_count": len(ir.pages),
        "analyzed_nodes": len(ir.nodes),
        "pages": {str(p.index): {"status": p.status} for p in ir.pages},
    }
    if cancel_check is not None and cancel_check():
        return "cancelled", payload, "用户取消"
    status = "partial" if result.mode == "llm_failed" else "completed"
    return status, payload, None


def _run_ask_task(task: dict) -> tuple[str, dict | None, str | None]:
    """执行 ask 任务：基于 FTS5 检索回答问题。"""
    from ocr_agent.analysis.qa import answer_question
    from ocr_agent.analysis.store import save_qa_finding

    params = task.get("params") or {}
    document_ids = task.get("document_ids") or []
    question = params.get("question", "")
    if len(document_ids) != 1 or not question.strip():
        return "failed", None, "ask 任务需要 1 个文档和一个 question"
    with _conn() as conn:
        answer_result = answer_question(document_ids[0], question, conn)
        # Q&A 记录溯源到当前文档最新的解析运行（与 FTS 检索所用运行一致）
        from ocr_agent.search.fts import get_latest_parse_run_id
        run_id = get_latest_parse_run_id(conn, document_ids[0]) or ""
        fid = save_qa_finding(conn, document_ids[0], run_id, question,
                              answer_result)
    result = {"type": "ask", "question": question,
              "answer": answer_result.get("answer", ""),
              "status": answer_result.get("status", "not_found"),
              "finding_id": fid,
              "evidence": answer_result.get("evidence", [])}
    status = "completed" if answer_result.get("status") == "supported" else "partial"
    return status, result, None


def main() -> int:
    db_file = config.db_path()
    db.init_db(db_file)
    stop_file = config.worker_stop_file()
    try:
        stop_file.unlink(missing_ok=True)  # 清理上次关闭可能残留的停止信号
    except OSError:
        pass

    with _conn() as conn:
        interrupted = db.mark_interrupted_tasks(conn)
        for task in interrupted:
            print(
                f"[worker] 启动检查：任务 {task['id']} 上次未正常结束，已标记为 failed",
                file=sys.stderr,
            )
        db.worker_heartbeat(conn, os.getpid())

    stop_event = threading.Event()

    def heartbeat_loop() -> None:
        while not stop_event.wait(config.HEARTBEAT_INTERVAL_S):
            try:
                with _conn() as conn:
                    db.worker_heartbeat(conn, os.getpid())
            except Exception as exc:  # 心跳失败不影响任务执行，下轮重试
                print(f"[worker] 心跳写入失败: {type(exc).__name__}", file=sys.stderr)

    threading.Thread(target=heartbeat_loop, name="heartbeat", daemon=True).start()

    watchdog_pid = config.parent_pid()
    print(f"[worker] started (pid={os.getpid()})", file=sys.stderr)

    try:
        while True:
            if _stop_requested():
                print("[worker] 收到停止信号，正常退出", file=sys.stderr)
                return 0
            if watchdog_pid is not None and not config.parent_process_alive(watchdog_pid):
                print(
                    f"[worker] 父进程 {watchdog_pid} 已退出，Worker 自动退出",
                    file=sys.stderr,
                )
                return 0
            with _conn() as conn:
                task = db.claim_next_task(conn)
                # 领取后再次确认：排队期间被取消的任务不再执行、不占队列
                if task is not None and db.is_cancel_requested(conn, task["id"]):
                    db.finish_task(conn, task["id"], status="cancelled",
                                   stop_reason="用户取消（任务在排队时已取消）")
                    task = None
            if task is None:
                stop_event.wait(config.WORKER_POLL_INTERVAL_S)
                continue
            def _current_cancel_check(task_id=task["id"]) -> bool:
                with _conn() as cancel_conn:
                    return db.is_cancel_requested(cancel_conn, task_id)

            if task["type"] == "parse":
                status, result, stop_reason = _run_parse_task(task)
                _finish(task["id"], status, result, stop_reason)
                continue
            if task["type"] == "analyze":
                status, result, stop_reason = _run_analyze_task(
                    task, cancel_check=_current_cancel_check)
                _finish(task["id"], status, result, stop_reason)
                continue
            if task["type"] == "ask":
                status, result, stop_reason = _run_ask_task(task)
                _finish(task["id"], status, result, stop_reason)
                continue
            if task["type"] == "agent":
                from ocr_agent.agent.runner import run_agent_task

                def _agent_cancel_check(task_id=task["id"]) -> bool:
                    with _conn() as cancel_conn:
                        return db.is_cancel_requested(cancel_conn, task_id)

                status, result, stop_reason = run_agent_task(
                    task, cancel_check=_agent_cancel_check)
                _finish(task["id"], status, result, stop_reason)
                continue
            run_mock_task(task)
    finally:
        stop_event.set()
        try:
            with _conn() as conn:
                db.set_meta(conn, "worker_stopped_at", db.now_iso())
        except Exception:
            pass
        print("[worker] stopped", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
