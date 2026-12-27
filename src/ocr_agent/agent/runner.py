"""Agent 任务在 Worker 内的执行入口与结果持久化。

- 工具经 ``tools.build_registry`` 绑定真实链路（不做任何 Mock）；
- 每轮决策记录写入任务结果（GUI 展示执行过程，普通界面只显示结论）；
- 最终答案的证据**必须先经程序校验**（复用任务包3 analysis.verify +
  ClauseIndex）：引文能在当前 ParseRun 的原文中逐字定位才允许作为证据落库
  并回绑真实节点（GUI 可块级高亮）；未通过校验的证据剔除并在结论中如实
  说明，绝不把编造引文当证据；
- 结束状态区分 completed / partial / needs_human / failed / cancelled：
  - completed：答案已交付且关键证据通过原文校验（或如实回答"无法确认"）；
  - partial：答案已给出，但没有任何通过校验的证据（可靠性存疑，需人工核对）；
  - needs_human：本地链路无法继续（如纯扫描件需人工云端 OCR）；
  - failed：模型/工具失败或达到预算无答案；cancelled：用户取消（不落库）。
"""

from __future__ import annotations

from ocr_agent import config, db
from ocr_agent.agent.engine import AgentEngine
from ocr_agent.agent.llm import LlmClient
from ocr_agent.agent.tools import ToolError, _ir_nodes_with_text, build_registry
from ocr_agent.analysis.clause_index import build_index_from_nodes
from ocr_agent.analysis.schema import EvidenceRef
from ocr_agent.analysis.store import save_qa_finding
from ocr_agent.analysis.verify import verify_evidence

_CONFIDENCE_TO_STATUS = {"high": "supported", "medium": "ambiguous",
                         "low": "not_found"}
_KNOWN_STATUSES = ("supported", "ambiguous", "conflicting",
                   "not_found", "unsupported")


def _conn():
    from ocr_agent import db as _db  # 防循环导入的惰性引用
    return _db.session(config.db_path())


def _verify_final_evidence(document_id: str, final) -> tuple[list[dict], list[str]]:
    """校验最终答案证据（同一 ParseRun、节点/页码/引文一致）。

    返回 (通过校验的证据列表, 说明列表)。只有引文能在原文逐字定位的证据
    才会保留（带回绑后的 node_id 与定位精度）；其余剔除并写明原因。
    """
    evidence = final.evidence or []
    if not evidence:
        return [], ["答案未附任何证据"]
    try:
        parse_run_id, nodes = _ir_nodes_with_text(_conn, document_id)
    except ToolError as exc:
        return [], [f"证据校验跳过（{exc.message}）"]
    index = build_index_from_nodes(document_id, parse_run_id, nodes)
    verified: list[dict] = []
    notes: list[str] = []
    for ev in evidence:
        try:
            page = int(ev.get("page_number", 0))
        except (TypeError, ValueError):
            page = 0
        ref = EvidenceRef(node_id=str(ev.get("node_id", "") or ""),
                          page_number=page,
                          quote=str(ev.get("quote", "") or ""))
        checked = verify_evidence(index, document_id, parse_run_id, ref)
        if checked.verified:
            verified.append({
                "page_number": checked.page_number,
                "node_id": checked.node_id,
                "quote": checked.quote,
                "precision": checked.precision or "page_only",
            })
        else:
            notes.append(
                f"第 {page + 1} 页证据未通过原文校验已剔除"
                f"（{('；'.join(checked.problems[:2]))[:120]}）")
    return verified, notes


def _decide_outcome(final, verified: list[dict], notes: list[str]
                    ) -> tuple[str, str, list[str]]:
    """按证据校验结果决定答案状态与任务状态。

    返回 (answer_status, task_status, notes)：
    - high/medium 置信度必须至少有一条通过校验的证据，否则降级为
      ambiguous 且任务记 partial（答案给出但可靠性存疑）；
    - low 置信度 = 如实说明"无法确认"，本身是诚实结论，任务记 completed。
    """
    status = _CONFIDENCE_TO_STATUS.get(final.confidence, "ambiguous")
    if status not in _KNOWN_STATUSES:
        status = "ambiguous"
    if final.confidence in ("high", "medium"):
        if not verified:
            notes = notes + ["答案没有可核验的原文证据，结论可靠性存疑，需人工核对"]
            return "ambiguous", "partial", notes
        return status, "completed", notes
    return status, "completed", notes


def run_agent_task(task: dict, *, cancel_check=None,
                   progress_cb=None) -> tuple[str, dict | None, str | None]:
    """执行 agent 任务。返回 (status, result, stop_reason)。"""
    from ocr_agent.agent.llm import validate_agent_llm_consent

    params = task.get("params") or {}
    goal = str(params.get("goal", "")).strip()
    document_ids = task.get("document_ids") or []
    if not goal:
        return "failed", None, "agent 任务需要非空 goal"
    if len(document_ids) != 1:
        return "failed", None, "agent 任务必须且只能指定一个文档"
    # 执行层第二道授权闸门（与 API 侧相互独立，fail closed）：
    # 授权无效/缺失 → 任务失败，绝不创建 LLM 客户端，零模型请求。
    consent_problems = validate_agent_llm_consent(
        params.get("llm_consent"), goal=goal)
    if consent_problems:
        return "failed", None, (
            "LLM 外发授权无效，未调用任何模型（仅大模型决策需要授权，"
            "本地工具链路未受影响）: " + "; ".join(consent_problems))
    document_id = document_ids[0]
    with _conn() as conn:
        if db.get_document(conn, document_id) is None:
            return "failed", None, f"文档不存在: {document_id}"

    def conn_getter():
        return _conn()

    def do_progress(round_no: int) -> None:
        if progress_cb is not None:
            progress_cb(round_no)
        try:
            with _conn() as conn:
                db.set_task_progress(
                    conn, task["id"],
                    min(90.0, 5.0 + round_no * 85.0 / max(1, config.agent_max_rounds())),
                    f"Agent 第 {round_no} 轮决策")
        except Exception:  # noqa: BLE001 — 进度失败不影响执行
            pass

    registry = build_registry(conn_getter, submit_sink=lambda r: r)
    # 任务包架构整改：Agent 决策调用走统一 Provider/Adapter（配置中心生效）
    from ocr_agent import model_config

    effective = model_config.effective_config("llm")
    llm = LlmClient(timeout_s=config.agent_llm_timeout_s(),
                    adapter=effective["adapter"] if effective else None)
    try:
        result = AgentEngine(
            llm, registry,
            max_rounds=config.agent_max_rounds(),
            budget_s=config.agent_budget_s(),
            cancel_check=cancel_check,
            progress_cb=do_progress,
        ).run(goal, document_id)
    finally:
        llm.close()

    finding_id = None
    task_status = {"completed": "completed", "cancelled": "cancelled",
                   "needs_human": "needs_human"}.get(result.status, "failed")
    if result.final is not None and task_status == "completed":
        # 证据校验（不通过的证据剔除并说明），再决定 completed/partial
        verified, notes = _verify_final_evidence(document_id, result.final)
        answer_status, outcome, notes = _decide_outcome(
            result.final, verified, notes)
        task_status = outcome
        try:
            with _conn() as conn:
                from ocr_agent.search.fts import get_latest_parse_run_id
                run_id = get_latest_parse_run_id(conn, document_id) or ""
                finding_id = save_qa_finding(
                    conn, document_id, run_id, goal,
                    {
                        "answer": result.final.answer,
                        "status": answer_status,
                        "evidence": verified,
                    },
                    kind="agent",
                    payload={
                        "confidence": result.final.confidence,
                        "stop_reason": result.final.stop_reason,
                        "evidence_total": len(result.final.evidence),
                        "evidence_verified": len(verified),
                        "notes": notes,
                    },
                )
        except Exception as exc:  # noqa: BLE001 — 落库失败不掩盖答案本身
            result.error = result.error or f"答案落库失败: {exc}"

    payload = result.to_dict()
    payload["type"] = "agent"
    payload["finding_id"] = finding_id
    # payload.status 与任务终态保持一致（如证据校验降级后的 partial），
    # 避免下游 GUI/测试读到引擎内部状态而产生歧义
    payload["status"] = task_status
    return task_status, payload, (result.stop_reason or result.error or None)
