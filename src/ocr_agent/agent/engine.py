"""Agent 决策引擎：LangGraph 编排的"决策 → 工具 → 反馈"循环。

任务包 4+5：决策循环迁移到 LangGraph ``StateGraph``（见
``agent.graph.AgentGraphRunner``：decide/execute 两个节点 + 条件边），
对外仍保留 ``AgentEngine`` 门面——Worker、runner 与测试的调用方式不变。

自主性约定（沿用并强化）：
- 引擎不编排固定工具顺序——只把用户目标、工具目录和每轮真实执行结果
  回传给 LLM，由其决定下一步；后续行动确实受前一轮结果影响；
- 证据不足时要求 submit_answer(confidence=low) 如实说明，不得编造；
- 达到轮数/预算上限或用户取消时如实停止，不伪装成功；
- 连续失败（工具报错/决策解析失败）达到上限即熔断停止，不空转；
- 工具表明需要人工介入（needs_human）时立即停止该状态，不继续消耗调用；
- 取消检查传入每一次 LLM 调用：等待模型返回期间取消同样立即生效。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ocr_agent.agent.tools import ToolRegistry

SYSTEM_PROMPT = """你是合同文档处理 Agent。用户给出一个关于当前文档的问题或目标，\
你通过调用工具逐步完成，并最终用 submit_answer 提交答案。

工具选择（按问题类型，不要一律全查）：
- 事实查询（主体/金额/日期/期限）：优先 get_findings（已有分析结论）或\
 extract_fields_preview（规则字段），再考虑 search_text 补充；
- 付款安排/权利义务/违约责任等跨条款问题：用 get_clause_context 按问题聚焦\
 取相关条款原文（含相邻条款与"见第X条"引用），跨主题问题可传多个焦点词；
- 关键词精确检索：search_text（未命中就换文中措辞/条款编号/领域词）；
- 文档未解析时先用 get_document_info 确认，再用 run_parse(engine="local")。
规则：
1. 每轮只输出一个 JSON 对象，二选一：
   {"thought": "简短决策理由", "tool": "工具名", "params": {...}}
   {"thought": "简短总结", "final": {"answer": "最终答案", "confidence": "high|medium|low", "evidence": [{"page_number": 页码(0起), "node_id": "工具返回的节点ID(如有)", "quote": "原文引文"}], "stop_reason": "停止原因"}}
2. 工具结果会作为下一轮输入回传给你；必须基于真实结果决策。
3. evidence 引文必须从工具返回的原文里逐字摘取（不要自己改写、概括或拼凑），\
   并带上对应 node_id；重要结论一条证据不够时给多条（不同条款各一条）。
4. 证据不足或合同未约定时不得编造确定性结论：用 confidence=low 提交并说明缺什么。
5. 严格遵守工具调用次数限制；完全相同的调用不会重复执行。
6. 完成或确定无法继续时，立即用 final 停止，不要空转。
"""


@dataclass
class AgentStep:
    """一轮执行记录：决策、工具、参数摘要、结果摘要、失败原因。"""

    round_no: int
    thought: str
    tool: str = ""
    params_summary: str = ""
    ok: bool = False
    result_summary: str = ""
    error: str = ""
    elapsed_s: float = 0.0
    decision_elapsed_s: float = 0.0

    def to_dict(self) -> dict:
        return {
            "round": self.round_no, "thought": self.thought,
            "tool": self.tool, "params_summary": self.params_summary,
            "ok": self.ok, "result_summary": self.result_summary,
            "error": self.error, "elapsed_s": self.elapsed_s,
            "decision_elapsed_s": self.decision_elapsed_s,
        }


@dataclass
class AgentFinal:
    answer: str
    confidence: str
    evidence: list[dict] = field(default_factory=list)
    stop_reason: str = ""

    def to_dict(self) -> dict:
        return {"answer": self.answer, "confidence": self.confidence,
                "evidence": self.evidence, "stop_reason": self.stop_reason}


@dataclass
class AgentRunResult:
    goal: str
    steps: list[AgentStep]
    final: AgentFinal | None
    rounds_used: int
    stop_reason: str
    status: str          # completed | partial | needs_human | failed | cancelled
    error: str = ""
    model_calls: int = 0
    total_tokens: int = 0

    def to_dict(self) -> dict:
        return {
            "goal": self.goal,
            "steps": [s.to_dict() for s in self.steps],
            "final": self.final.to_dict() if self.final else None,
            "rounds_used": self.rounds_used,
            "stop_reason": self.stop_reason,
            "status": self.status,
            "error": self.error,
            "model_calls": self.model_calls,
            "total_tokens": self.total_tokens,
        }


def _clean_evidence(items: list) -> list[dict]:
    """把模型给的证据列表压成固定结构（页码 0 起、可选 node_id、逐字引文）。"""
    cleaned = []
    for entry in items or []:
        if not isinstance(entry, dict):
            continue
        try:
            page = int(entry.get("page_number", 0))
        except (TypeError, ValueError):
            page = 0
        cleaned.append({
            "page_number": page,
            "node_id": str(entry.get("node_id", "") or "")[:80],
            "quote": str(entry.get("quote", ""))[:300],
        })
    return cleaned[:8]


class AgentEngine:
    """多轮决策循环（LangGraph 编排）。

    LLM 经 ``llm`` 注入（测试可脚本化），工具经注册表真实执行。
    ``run()`` 返回与既有契约完全一致的 ``AgentRunResult``。
    """

    def __init__(self, llm, registry: ToolRegistry, *,
                 max_rounds: int = 10, budget_s: float = 240.0,
                 max_consecutive_failures: int = 3,
                 cancel_check=None, progress_cb=None) -> None:
        from ocr_agent.agent.graph import AgentGraphRunner

        self.llm = llm
        self.registry = registry
        self.max_rounds = max_rounds
        self.budget_s = budget_s
        self.max_consecutive_failures = max(1, int(max_consecutive_failures))
        self.cancel_check = cancel_check or (lambda: False)
        self.progress_cb = progress_cb or (lambda round_no: None)
        self._runner = AgentGraphRunner(
            llm, registry,
            max_rounds=max_rounds, budget_s=budget_s,
            max_consecutive_failures=self.max_consecutive_failures,
            cancel_check=self.cancel_check, progress_cb=self.progress_cb)

    def run(self, goal: str, document_id: str) -> AgentRunResult:
        state = self._runner.run(goal, document_id)
        steps = [AgentStep(
            round_no=int(d.get("round", 0)),
            thought=str(d.get("thought", "")),
            tool=str(d.get("tool", "")),
            params_summary=str(d.get("params_summary", "")),
            ok=bool(d.get("ok")),
            result_summary=str(d.get("result_summary", "")),
            error=str(d.get("error", "")),
            elapsed_s=float(d.get("elapsed_s", 0.0)),
            decision_elapsed_s=float(d.get("decision_elapsed_s", 0.0)),
        ) for d in state.get("steps") or []]
        final_data = state.get("final")
        final = None
        if final_data:
            final = AgentFinal(
                answer=str(final_data.get("answer", "")),
                confidence=str(final_data.get("confidence", "medium")),
                evidence=_clean_evidence(final_data.get("evidence")),
                stop_reason=str(final_data.get("stop_reason", "")),
            )
        return AgentRunResult(
            goal=goal, steps=steps, final=final,
            rounds_used=len(steps),
            stop_reason=str(state.get("stop_reason", "")),
            status=str(state.get("status", "failed")),
            error=str(state.get("error", "")),
            model_calls=int(state.get("model_calls", 0)),
            total_tokens=int(state.get("total_tokens", 0)),
        )
