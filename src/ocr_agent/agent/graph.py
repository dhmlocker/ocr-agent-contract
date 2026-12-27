"""任务包 4+5 · Agent 决策循环的 LangGraph 编排。

用 LangGraph ``StateGraph`` 把既有受约束 Agent 的"模型决策 → 工具执行 →
结果反馈 → 停止条件"整合为显式的图结构（取代手写 while 循环）：

    START → decide ─┬─→ execute ─┬─→ decide（工具结果回传，继续决策）
                    │            └─→ END（needs_human / 取消 / 预算 / 熔断）
                    └─→ END（提交答案 / 取消 / 预算 / 熔断 / 轮数上限）

保留的既有约束（不因迁移而改变）：
- 工具白名单与参数校验、重复调用拦截、单工具/总调用上限（ToolRegistry）；
- 每轮取消检查 + 取消回调传入 LLM 调用内部（等待模型期间取消立即生效）；
- 时间预算、轮数上限、连续失败熔断；
- needs_human（工具表明需人工介入，如纯扫描件）立即如实停止；
- 证据不足时 confidence=low 如实提交，不编造。

设计边界：
- 不引入多 Agent、记忆系统或新存储；LLM 与工具仍是既有实现
  （``agent.llm.LlmClient`` / ``agent.tools.ToolRegistry``），LangGraph 只做
  状态与编排；状态全部是可序列化的 plain dict。
"""

from __future__ import annotations

import json
import time
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.errors import GraphRecursionError

from ocr_agent.agent.llm import LlmError, parse_decision
from ocr_agent.agent.tools import ToolRegistry


class AgentState(TypedDict, total=False):
    """图状态：全部 plain dict（节点返回完整覆盖更新）。"""

    goal: str
    document_id: str
    messages: list[dict]           # LLM 对话记录（system/user/assistant）
    steps: list[dict]              # 每轮执行记录（AgentStep.to_dict 结构）
    round_no: int
    consecutive_failures: int
    started_at: float
    final: dict | None             # {"answer","confidence","evidence","stop_reason"}
    status: str                    # running/completed/partial/needs_human/failed/cancelled
    stop_reason: str
    error: str
    model_calls: int
    total_tokens: int
    pending_tool: str              # decide→execute 传递：待执行工具名
    pending_params: dict
    pending_thought: str           # 决策理由（记录进执行步骤）
    next_action: str               # 路由键：decide/execute/END


def _step_record(round_no: int, thought: str, tool: str, params: dict, *,
                 ok: bool, result_summary: str = "", error: str = "",
                 elapsed_s: float = 0.0,
                 decision_elapsed_s: float = 0.0) -> dict:
    return {
        "round": round_no, "thought": thought, "tool": tool,
        "params_summary": ", ".join(
            f"{k}={str(v)[:40]}{'…' if len(str(v)) > 40 else ''}"
            for k, v in (params or {}).items()) or "-",
        "ok": ok, "result_summary": result_summary, "error": error,
        "elapsed_s": elapsed_s, "decision_elapsed_s": decision_elapsed_s,
    }


def _clip(text: str, limit: int = 300) -> str:
    return text[:limit] + ("…" if len(text) > limit else "")


def _summarize_result(result: dict | None) -> str:
    if not result:
        return ""
    try:
        text = json.dumps(result, ensure_ascii=False)
    except (TypeError, ValueError):
        text = str(result)
    return _clip(text, 300)


class AgentGraphRunner:
    """LangGraph 决策循环执行器（engine.AgentEngine 的内部实现）。"""

    def __init__(self, llm, registry: ToolRegistry, *, max_rounds: int,
                 budget_s: float, max_consecutive_failures: int,
                 cancel_check, progress_cb) -> None:
        self.llm = llm
        self.registry = registry
        self.max_rounds = max(1, int(max_rounds))
        self.budget_s = budget_s
        self.max_consecutive_failures = max(1, int(max_consecutive_failures))
        self.cancel_check = cancel_check or (lambda: False)
        self.progress_cb = progress_cb or (lambda round_no: None)
        self.app = self._build()

    # ---------------------------------------------------------------- 图结构

    def _build(self):
        graph = StateGraph(AgentState)
        graph.add_node("decide", self._node_decide)
        graph.add_node("execute", self._node_execute)
        graph.add_edge(START, "decide")
        graph.add_conditional_edges(
            "decide", self._route_after_decide,
            {"decide": "decide", "execute": "execute", END: END})
        graph.add_conditional_edges(
            "execute", self._route_after_execute,
            {"decide": "decide", END: END})
        return graph.compile()

    @staticmethod
    def _route_after_decide(state: AgentState) -> str:
        return state.get("next_action") or END

    @staticmethod
    def _route_after_execute(state: AgentState) -> str:
        return state.get("next_action") or END

    def _finish(self, state: AgentState, *, status: str, stop_reason: str,
                error: str = "", **extra: Any) -> dict:
        """统一收尾：在最新状态上置终态并路由 END。"""
        update = dict(state)
        update.update({"status": status, "stop_reason": stop_reason,
                       "error": error, "next_action": END})
        update.update(extra)
        return update

    # ---------------------------------------------------------------- 节点

    def _node_decide(self, state: AgentState) -> dict:
        round_no = int(state.get("round_no", 0)) + 1
        started_at = state.get("started_at") or time.perf_counter()
        steps = list(state.get("steps") or [])
        messages = list(state.get("messages") or [])
        failures = int(state.get("consecutive_failures", 0))
        base = {"round_no": round_no, "steps": steps, "messages": messages,
                "consecutive_failures": failures, "started_at": started_at}

        self.progress_cb(round_no)
        if self.cancel_check():
            return self._finish(base, status="cancelled", stop_reason="用户取消")
        elapsed = time.perf_counter() - started_at
        if elapsed >= self.budget_s:
            return self._finish(
                base, status="failed",
                stop_reason=f"达到时间预算 {self.budget_s:.0f}s"
                            f"（已执行 {elapsed:.0f}s）")
        if failures >= self.max_consecutive_failures:
            return self._finish(
                base, status="failed",
                stop_reason=(f"连续 {failures} 次工具/决策失败，已停止"
                             "（避免无意义空转）；可调整问题后重试"))
        if round_no > self.max_rounds:
            return self._finish(base, status="failed",
                                stop_reason=f"达到最大轮数 {self.max_rounds}")

        # ---- 决策轮：LLM（取消回调传入调用内部，等待期间取消立即生效）----
        model_calls = int(state.get("model_calls", 0))
        total_tokens = int(state.get("total_tokens", 0))
        try:
            reply = self.llm.chat(messages, cancel_check=self.cancel_check,
                                  stream=True)
        except LlmError as exc:
            if exc.code == "LLM_CANCELLED":
                return self._finish(base, status="cancelled",
                                    stop_reason="用户取消")
            return self._finish(
                base, status="failed",
                stop_reason=f"LLM 调用失败：{exc.code}", error=str(exc))
        model_calls += 1
        total_tokens += int(reply.total_tokens or 0)

        try:
            decision = parse_decision(reply.content)
        except LlmError as exc:
            steps.append(_step_record(
                round_no, "", "", {}, ok=False,
                error=(f"{exc.code}: {exc.message}（原始输出前200字："
                       f"{reply.content[:200]}）"),
                decision_elapsed_s=reply.elapsed_s))
            messages = messages + [
                {"role": "assistant", "content": reply.content},
                {"role": "user", "content": (
                    f"你的输出无法解析（{exc.message}）。"
                    "请严格按约定重新输出 JSON。")},
            ]
            return dict(base, steps=steps, messages=messages,
                        model_calls=model_calls, total_tokens=total_tokens,
                        consecutive_failures=failures + 1,
                        next_action="decide")

        thought = str(decision.get("thought", ""))
        # ---- 终止：提交答案 ----
        if "final" in decision:
            data = decision["final"] or {}
            final = {
                "answer": str(data.get("answer", "")),
                "confidence": str(data.get("confidence", "medium")),
                "evidence": data.get("evidence") or [],
                "stop_reason": str(data.get("stop_reason", "")),
            }
            steps.append(_step_record(
                round_no, thought, "final",
                {"answer": final["answer"][:40],
                 "confidence": final["confidence"]},
                ok=True, result_summary=f"提交答案（{len(final['evidence'])} 条证据）",
                decision_elapsed_s=reply.elapsed_s))
            return self._finish(
                dict(base, steps=steps, model_calls=model_calls,
                     total_tokens=total_tokens),
                status="completed",
                stop_reason=final["stop_reason"] or "任务完成", final=final)

        # ---- 工具轮：交给 execute 节点真实执行 ----
        tool_name = str(decision.get("tool", ""))
        params = decision.get("params", {}) or {}
        return dict(base, model_calls=model_calls, total_tokens=total_tokens,
                    pending_tool=tool_name, pending_params=params,
                    pending_thought=thought, next_action="execute")

    def _node_execute(self, state: AgentState) -> dict:
        round_no = int(state.get("round_no", 0))
        steps = list(state.get("steps") or [])
        messages = list(state.get("messages") or [])
        failures = int(state.get("consecutive_failures", 0))
        tool_name = str(state.get("pending_tool", ""))
        params = dict(state.get("pending_params") or {})
        thought = str(state.get("pending_thought", ""))
        base = {"steps": steps, "messages": messages,
                "consecutive_failures": failures}

        call = self.registry.call(tool_name, params)

        # ---- 终止工具 submit_answer：成功即提交答案 ----
        if tool_name == "submit_answer" and call.ok:
            data = call.result or {}
            final = {
                "answer": str(data.get("answer", "")),
                "confidence": str(data.get("confidence", "medium")),
                "evidence": data.get("evidence") or [],
                "stop_reason": str(data.get("stop_reason", "")),
            }
            steps.append(_step_record(
                round_no, thought, tool_name, params, ok=True,
                result_summary=f"提交答案（{len(final['evidence'])} 条证据）",
                elapsed_s=call.elapsed_s))
            return self._finish(
                dict(base, steps=steps),
                status="completed",
                stop_reason=final["stop_reason"] or "任务完成", final=final)

        steps.append(_step_record(
            round_no, thought, tool_name, params, ok=call.ok,
            result_summary=_summarize_result(call.result) if call.ok else "",
            error=call.error or "", elapsed_s=call.elapsed_s))

        # ---- 工具表明需要人工介入：立即如实停止 ----
        if call.ok and (call.result or {}).get("needs_human"):
            return self._finish(
                base, status="needs_human",
                stop_reason=str(call.result.get("needs_human_reason")
                                or "需要人工处理"))

        if not call.ok:
            failures += 1
        else:
            failures = 0

        # ---- 把真实工具结果回传，驱动下一轮决策 ----
        observation = (json.dumps(call.result, ensure_ascii=False)
                       if call.ok else (call.error or "执行失败"))
        messages = messages + [
            {"role": "user", "content": (
                f"工具 {tool_name} 执行结果（真实）：\n{observation}\n"
                "请基于该结果决定下一步（继续调用工具或提交 final）。")},
        ]
        return dict(base, steps=steps, messages=messages,
                    consecutive_failures=failures, next_action="decide")

    # ---------------------------------------------------------------- 入口

    def run(self, goal: str, document_id: str) -> dict:
        """执行图；返回最终状态（plain dict）。"""
        from ocr_agent.agent.engine import SYSTEM_PROMPT

        catalog_json = json.dumps(self.registry.catalog(),
                                  ensure_ascii=False, indent=1)
        initial: AgentState = {
            "goal": goal,
            "document_id": document_id,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": (
                    f"用户目标：{goal}\n当前文档 ID：{document_id}\n"
                    f"可用工具目录（JSON）：\n{catalog_json}\n"
                    "请从理解目标开始，自主决定第一步。")},
            ],
            "steps": [],
            "round_no": 0,
            "consecutive_failures": 0,
            "started_at": time.perf_counter(),
            "final": None,
            "status": "failed",
            "stop_reason": "",
            "error": "",
            "model_calls": 0,
            "total_tokens": 0,
        }
        try:
            return self.app.invoke(
                initial,
                config={"recursion_limit": self.max_rounds * 2 + 8},
            )
        except GraphRecursionError:
            # 轮数上限已在 decide 节点内自行执行；此处是兜底（不应到达）
            state = dict(initial)
            state["status"] = "failed"
            state["stop_reason"] = f"达到最大轮数 {self.max_rounds}"
            return state
