"""Agent 工具注册表：统一参数校验、白名单、调用限制；全部对接真实链路。

安全约定：
- 工具白名单硬编码于 registry；``run_parse`` 仅允许 local 引擎——云端
  OCR/上传必须由用户逐次明确授权，Agent 无权自行触发（阶段 4 红线）；
- 每个工具声明参数 schema（类型/必填/范围），调用前统一校验；
- 同一工具 + 相同参数的重复调用在第二次起被拒绝（防止空转），错误信息
  会作为工具结果回传给 LLM，促使改变策略；
- 工具结果一律截断到有限长度，防止上下文膨胀。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from typing import Any, Callable

from ocr_agent import db
from ocr_agent.analysis.clause_index import (
    DEFAULT_TOPICS,
    ClauseIndex,
    IndexedNode,
    Topic,
    build_index_from_nodes,
)
from ocr_agent.analysis.qa import answer_question
from ocr_agent.analysis.store import get_findings
from ocr_agent.parsing.runner import (
    ParsingError,
    load_ir,
    parse_pdf,
    run_engine_matches,
)
from ocr_agent.search.fts import search_clauses

RESULT_MAX_CHARS = 4000
# get_clause_context 的输出预算：节点数与总字符都有硬上限，
# 防止上下文膨胀（工具结果会原样进入下一轮模型消息）
CLAUSE_CONTEXT_MAX_NODES = 12
CLAUSE_CONTEXT_NODE_CHARS = 700
CLAUSE_CONTEXT_TOTAL_CHARS = 6000


class ToolError(RuntimeError):
    """工具调用的稳定错误（code 用于上层与测试断言）。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass
class ToolSpec:
    """一个 Agent 可调用工具的完整描述。"""

    name: str
    description: str
    params: dict[str, dict[str, Any]]   # 参数名 -> {"type", "required", "max"...}
    fn: Callable[..., dict]
    max_calls: int = 6                  # 单工具最大调用次数


@dataclass
class ToolCall:
    tool: str
    params: dict
    ok: bool
    result: dict | None = None
    error: str | None = None
    elapsed_s: float = 0.0


def _clip(value: Any, limit: int = RESULT_MAX_CHARS) -> Any:
    if isinstance(value, str) and len(value) > limit:
        return value[:limit] + f"…（截断，共 {len(value)} 字符）"
    return value


def _clip_result(result: dict) -> dict:
    return {k: _clip(v) for k, v in result.items()}


def _json_params(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(value)


class ToolRegistry:
    """工具白名单 + 参数校验 + 调用计数/重复控制。"""

    def __init__(self, specs: list[ToolSpec]) -> None:
        self._specs: dict[str, ToolSpec] = {s.name: s for s in specs}
        self.calls: list[ToolCall] = []
        self._counts: dict[str, int] = {s.name: 0 for s in specs}
        self._seen_signatures: set[str] = set()

    # ---- 元数据（给 LLM 的工具说明） ----

    def catalog(self) -> list[dict]:
        return [
            {"name": s.name, "description": s.description,
             "params": s.params, "max_calls": s.max_calls}
            for s in self._specs.values()
        ]

    # ---- 校验与调用 ----

    def _validate(self, spec: ToolSpec, params: dict) -> None:
        if not isinstance(params, dict):
            raise ToolError("INVALID_PARAMS", "params 必须是对象")
        unknown = set(params) - set(spec.params)
        if unknown:
            raise ToolError("INVALID_PARAMS",
                            f"未知参数: {sorted(unknown)}（允许: {sorted(spec.params)}）")
        for name, rule in spec.params.items():
            value = params.get(name)
            if value is None:
                if rule.get("required"):
                    raise ToolError("INVALID_PARAMS", f"缺少必填参数: {name}")
                continue
            vtype = rule.get("type", "string")
            if vtype == "string" and not isinstance(value, str):
                raise ToolError("INVALID_PARAMS", f"参数 {name} 必须为字符串")
            if vtype == "integer":
                if not isinstance(value, int) or isinstance(value, bool):
                    raise ToolError("INVALID_PARAMS", f"参数 {name} 必须为整数")
                if "min" in rule and value < rule["min"]:
                    raise ToolError("INVALID_PARAMS",
                                    f"参数 {name} 必须 >= {rule['min']}")
                if "max" in rule and value > rule["max"]:
                    raise ToolError("INVALID_PARAMS",
                                    f"参数 {name} 必须 <= {rule['max']}")
            if vtype == "array" and not isinstance(value, list):
                raise ToolError("INVALID_PARAMS", f"参数 {name} 必须为数组")

    def call(self, tool: str, params: dict) -> ToolCall:
        """校验并执行工具；一切拒绝也作为 ToolCall 返回（回传给 LLM）。"""
        import time as _time

        started = _time.perf_counter()
        params = params if isinstance(params, dict) else {}
        spec = self._specs.get(tool)
        if spec is None:
            record = ToolCall(tool, params, ok=False,
                              error=f"UNKNOWN_TOOL: 工具不存在。可用工具: "
                                    f"{sorted(self._specs)}")
            self.calls.append(record)
            return record
        try:
            self._validate(spec, params)
        except ToolError as exc:
            record = ToolCall(tool, params, ok=False, error=str(exc))
            self.calls.append(record)
            return record
        if self._counts[tool] >= spec.max_calls:
            record = ToolCall(
                tool, params, ok=False,
                error=f"CALL_LIMIT: 工具 {tool} 已达最大调用次数 {spec.max_calls}，"
                      "请基于已有结果改变策略或提交答案")
            self.calls.append(record)
            return record
        signature = hashlib.sha256(
            f"{tool}|{_json_params(params)}".encode("utf-8")).hexdigest()
        if signature in self._seen_signatures:
            record = ToolCall(
                tool, params, ok=False,
                error="REPEATED_CALL: 完全相同的调用刚才已执行且结果不变，"
                      "请调整参数/关键词或依据现有结果决策")
            self.calls.append(record)
            return record
        self._seen_signatures.add(signature)
        self._counts[tool] += 1
        try:
            result = spec.fn(**params)
            record = ToolCall(tool, params, ok=True,
                              result=_clip_result(result),
                              elapsed_s=round(_time.perf_counter() - started, 3))
            if tool == "run_parse" and record.ok:
                # 解析改变了底层状态（IR/索引重建）：此前的重复调用防护
                # 全部失效，允许对相同查询的合法重试（如解析后重新检索）
                self._seen_signatures.clear()
        except ToolError as exc:
            record = ToolCall(tool, params, ok=False, error=str(exc),
                              elapsed_s=round(_time.perf_counter() - started, 3))
        except Exception as exc:  # noqa: BLE001 — 工具异常如实回传 LLM
            record = ToolCall(
                tool, params, ok=False,
                error=f"{type(exc).__name__}: {exc}",
                elapsed_s=round(_time.perf_counter() - started, 3))
        self.calls.append(record)
        return record


# ---------------------------------------------------------------------------
# 真实工具实现（工厂：绑定当前文档上下文与 DB 连接获取器）


def _document_info(conn_getter, document_id: str) -> dict:
    with conn_getter() as conn:
        doc = db.get_document(conn, document_id)
        if doc is None:
            raise ToolError("DOCUMENT_NOT_FOUND", f"文档不存在: {document_id}")
        runs = conn.execute(
            "SELECT id, engine, status, created_at, ir_artifact IS NOT NULL "
            "AS has_ir FROM parse_runs WHERE document_id=? ORDER BY created_at DESC",
            (document_id,)).fetchall()
    return {
        "document_id": doc["id"],
        "name": doc["original_name"],
        "page_count": doc["page_count"],
        "size_mb": round(doc["size_bytes"] / (1024 * 1024), 2),
        "parse_runs": [
            {"run_id": r["id"], "engine": r["engine"], "status": r["status"],
             "created_at": r["created_at"], "has_ir": bool(r["has_ir"])}
            for r in runs
        ],
        "latest_run_has_ir": bool(runs and runs[0]["has_ir"]),
    }


def _ir_summary(conn_getter, document_id: str) -> dict:
    with conn_getter() as conn:
        row = conn.execute(
            "SELECT id FROM parse_runs WHERE document_id=? AND ir_artifact IS NOT NULL "
            "ORDER BY created_at DESC LIMIT 1", (document_id,)).fetchone()
    if row is None:
        raise ToolError("IR_NOT_AVAILABLE",
                        "该文档尚无解析产物（IR），需要先执行解析")
    ir = load_ir(row["id"])
    titles = [n.text.strip()[:40] for n in ir.nodes if n.type == "title"][:12]
    chars = sum(len(n.text) for n in ir.nodes)
    result = {
        "parse_run_id": ir.parse_run_id,
        "pages": len(ir.pages),
        "node_count": len(ir.nodes),
        "text_chars": chars,
        "table_count": len(ir.tables),
        "titles": titles,
    }
    if chars == 0:
        # 纯扫描件：本地链路无可检索文本，任何后续工具都无意义——
        # 如实报告需要人工执行云端 OCR（涉及外发授权，Agent 无权自行触发）
        result["needs_human"] = True
        result["needs_human_reason"] = (
            "文档已解析但未提取到任何文字（疑似纯扫描件）。本地工具链路无法"
            "回答问题；需要用户在界面手动执行云端 OCR 解析（需外发授权）后重试")
    return result


def _search_text(conn_getter, document_id: str, query: str,
                 limit: int = 8) -> dict:
    with conn_getter() as conn:
        hits = search_clauses(conn, document_id, query, limit=limit)
    return {
        "query": query,
        "hit_count": len(hits),
        "hits": [{"page_number": h["page_number"], "quote": h["quote"][:300],
                  "node_id": h["node_id"], "bbox": h.get("bbox"),
                  "precision": h.get("precision")} for h in hits],
        "hint": "" if hits else "未命中。建议：换用文中出现的措辞/条款编号/领域词再试",
    }


def _extract_fields_preview(conn_getter, document_id: str) -> dict:
    """字段预览（与合同分析共用语义引擎的规则模式；不发起任何模型调用）。"""
    from ocr_agent.analysis.engine import AnalyzeOptions, analyze_from_ir

    with conn_getter() as conn:
        row = conn.execute(
            "SELECT id FROM parse_runs WHERE document_id=? AND ir_artifact IS NOT NULL "
            "ORDER BY created_at DESC LIMIT 1", (document_id,)).fetchone()
    if row is None:
        raise ToolError("IR_NOT_AVAILABLE", "该文档尚无解析产物，需要先执行解析")
    ir = load_ir(row["id"])
    result = analyze_from_ir(document_id, ir.parse_run_id, ir,
                             options=AnalyzeOptions(mode="rule"))
    return {
        "parse_run_id": ir.parse_run_id,
        "analyze_mode": result.mode,
        "field_count": len(result.items),
        "fields": [
            {"field_name": item.key, "value": item.value,
             "status": item.status, "role_label": item.role_label,
             "page_number": (item.evidence[0].page_number
                             if item.evidence else None),
             "quote": (item.evidence[0].quote[:160] if item.evidence else "")}
            for item in result.items
        ],
    }


def _answer_question(conn_getter, document_id: str, question: str) -> dict:
    with conn_getter() as conn:
        result = answer_question(document_id, question, conn)
    return {
        "answer": result.get("answer", ""),
        "status": result.get("status"),
        "evidence": [
            {"page_number": ev.get("page_number"), "quote": str(ev.get("quote", ""))[:200]}
            for ev in (result.get("evidence") or [])[:5]
        ],
    }


def _ir_nodes_with_text(conn_getter, document_id: str) -> tuple[str, list[dict]]:
    """加载最新有 IR 的 ParseRun 及其节点（Agent 工具与 analyze_from_ir 同源）。"""
    with conn_getter() as conn:
        row = conn.execute(
            "SELECT id FROM parse_runs WHERE document_id=? AND ir_artifact IS NOT NULL "
            "ORDER BY created_at DESC LIMIT 1", (document_id,)).fetchone()
    if row is None:
        raise ToolError("IR_NOT_AVAILABLE", "该文档尚无解析产物，需要先执行解析")
    ir = load_ir(row["id"])
    sources = {source.id: source for source in ir.sources}
    nodes = []
    for node in ir.nodes:
        source = sources[node.source_ids[0]]
        nodes.append({"id": node.id, "text": node.text, "type": node.type,
                      "page": source.page, "precision": source.precision})
    return ir.parse_run_id, nodes


def _match_topics(focus: str) -> list[Topic]:
    """按问题文本匹配相关主题（不是每次全跑六主题——只取命中的 1~2 个）。"""
    text = focus or ""
    matched: list[Topic] = []
    for topic in DEFAULT_TOPICS:
        hits = sum(1 for term in topic.terms if term and term in text)
        if hits:
            matched.append((hits, topic))
    matched.sort(key=lambda pair: -pair[0])
    return [topic for _, topic in matched[:2]]


def _split_focus_terms(focus: str) -> list[str]:
    """把焦点文本拆成检索词（去虚词，保留领域词）。"""
    import re as _re
    stop = {"的", "是", "了", "吗", "呢", "什么", "哪些", "如何", "怎样", "多少",
            "请问", "合同", "本合同", "以及", "还有", "和", "与", "或"}
    segments = [s.strip() for s in _re.split(r"[？?，,。.\s、；;！!]+", focus or "")]
    terms = [s for s in segments if s and s not in stop and len(s) >= 2]
    return terms or ([focus.strip()] if focus.strip() else [])


def _format_context_nodes(nodes: list[IndexedNode], index: ClauseIndex) -> list[dict]:
    """把候选节点压成有限输出（截断文本、带所属条款标题与定位精度）。"""
    out: list[dict] = []
    used = 0
    for node in nodes:
        text = node.text
        if len(text) > CLAUSE_CONTEXT_NODE_CHARS:
            text = text[:CLAUSE_CONTEXT_NODE_CHARS] + "…（截断）"
        if used + len(text) > CLAUSE_CONTEXT_TOTAL_CHARS:
            break
        used += len(text)
        heading = index.heading_of(node)
        out.append({
            "node_id": node.node_id,
            "page_number": node.page,
            "clause_heading": (heading.text.strip()[:30]
                               if heading is not None and heading.text != node.text
                               else ""),
            "text": text,
            "precision": node.precision or "page_only",
        })
    return out


def _get_clause_context(conn_getter, document_id: str, focus: str) -> dict:
    """按问题聚焦取相关条款原文（任务包3 ClauseIndex 的按需复用）。

    - 只分析问题命中的主题（1~2 个），绝不默认执行六主题完整分析；
    - 候选 = 主题检索命中 + 相邻节点 + "见第X条"引用条款，全文档覆盖；
    - 无主题命中时退化为按焦点词直接全文检索；
    - 输出带 node_id/页码/精度，供模型摘取为可核验证据。
    """
    parse_run_id, nodes = _ir_nodes_with_text(conn_getter, document_id)
    index = build_index_from_nodes(document_id, parse_run_id, nodes)
    topics = _match_topics(focus)
    picked: dict[str, IndexedNode] = {}
    topics_matched: list[str] = []
    if topics:
        groups, _gaps = index.build_groups(
            topics, topic_chars=CLAUSE_CONTEXT_TOTAL_CHARS,
            total_chars=CLAUSE_CONTEXT_TOTAL_CHARS)
        for group in groups:
            topics_matched.append(group.title)
            for node in group.nodes:
                picked.setdefault(node.node_id, node)
    if not picked:
        # 焦点词直接全文检索（子串匹配，兜底 FTS 未命中的场景）
        terms = _split_focus_terms(focus)
        for node in index.search(terms, limit=CLAUSE_CONTEXT_MAX_NODES * 2):
            picked.setdefault(node.node_id, node)
            for neighbor in index.context_of(node, 1):
                picked.setdefault(neighbor.node_id, neighbor)
    if not picked:
        return {
            "parse_run_id": parse_run_id,
            "focus": focus,
            "topics_matched": topics_matched,
            "node_count": 0,
            "nodes": [],
            "note": "未检索到与问题相关的条款候选；建议换用文中出现的措辞再试，"
                    "或用 search_text 精确检索",
        }
    ordered = sorted(picked.values(), key=lambda node: node.order)
    # 数量裁剪：优先保留条款标题节点与靠前的命中，总量受硬上限约束
    ordered.sort(key=lambda node: (0 if node.is_heading else 1, node.order))
    limited = ordered[:CLAUSE_CONTEXT_MAX_NODES]
    limited.sort(key=lambda node: node.order)
    return {
        "parse_run_id": parse_run_id,
        "focus": focus,
        "topics_matched": topics_matched,
        "node_count": len(limited),
        "nodes": _format_context_nodes(limited, index),
        "note": "以上为与问题相关的条款原文（含相邻条款）；引用时逐字摘取并带 node_id",
    }


def _get_findings(conn_getter, document_id: str) -> dict:
    with conn_getter() as conn:
        findings = get_findings(conn, document_id)
    return {
        "finding_count": len(findings),
        "findings": [
            {"kind": f.get("kind"), "field_name": f.get("field_name"),
             "question": f.get("question"), "value": f.get("value"),
             "semantic_status": f.get("semantic_status"),
             "role_label": (f.get("payload") or {}).get("role_label"),
             "notes": (f.get("payload") or {}).get("notes") or [],
             "review_status": f.get("review_status")}
            for f in findings[:20]
        ],
    }


def _run_parse(conn_getter, document_id: str, engine: str = "local") -> dict:
    """重新执行解析（真实全链路，含 FTS 索引）。

    白名单限制：engine 仅允许 local——云端上传必须由用户逐次授权，
    Agent 无权触发云端请求；
    重复守卫：该文档已有同引擎有效解析结果时拒绝重复解析（与 API
    提交守卫一致），Agent 应改用检索/抽取等工具利用已有结果。
    """
    if engine != "local":
        raise ToolError(
            "ENGINE_FORBIDDEN",
            f"Agent 仅可使用 local 引擎（收到 {engine!r}）；云端解析涉及"
            "文档外发授权，必须由用户在界面手动执行")
    with conn_getter() as conn:
        existing = db.latest_valid_parse_run(conn, document_id)
    if existing is not None and run_engine_matches(existing["engine"], "local"):
        raise ToolError(
            "PARSE_ALREADY_DONE",
            f"该文档已有本地解析结果（{existing['id']}，{existing['created_at']}），"
            "无需重新解析；请直接使用 search_text / extract_fields_preview / "
            "get_ir_summary 利用已有结果")
    try:
        run = parse_pdf(document_id, engine="local")
    except ParsingError as exc:
        raise ToolError(exc.code, exc.message) from exc
    # 本地解析后仍无任何文字：纯扫描件，本地链路无法继续——如实上报
    # 需要人工执行云端 OCR（涉及外发授权，Agent 无权自行触发）
    try:
        ir = load_ir(run.id)
        chars = sum(len(node.text) for node in ir.nodes)
    except Exception:  # noqa: BLE001 — IR 读取失败按原结果返回
        ir, chars = None, -1
    result = {
        "parse_run_id": run.id,
        "engine": run.engine,
        "status": run.status,
        "pages": run.page_statuses,
        "text_chars": chars if chars >= 0 else None,
        "note": "解析完成并已建立全文索引，可继续 search_text/get_clause_context/"
                "extract_fields_preview",
    }
    if chars == 0:
        result["needs_human"] = True
        result["needs_human_reason"] = (
            "本地解析完成但未提取到任何文字（疑似纯扫描件），无法继续回答。"
            "需要用户在界面手动执行云端 OCR 解析（需外发授权）后重试")
    return result


def submit_answer(answer: str, confidence: str = "medium",
                  evidence: list[dict] | None = None,
                  stop_reason: str = "") -> dict:
    """终止工具：提交最终答案与证据清单（由引擎保存为 finding）。

    证据条目允许携带 node_id（来自检索/条款上下文工具的返回值）：
    落库前会经程序校验回绑真实节点，跨条款结论可给多条证据（最多 8 条）。
    """
    if not isinstance(answer, str) or not answer.strip():
        raise ToolError("INVALID_PARAMS", "answer 不能为空")
    if confidence not in ("high", "medium", "low"):
        raise ToolError("INVALID_PARAMS",
                        "confidence 必须为 high/medium/low")
    clean_evidence = []
    for ev in (evidence or [])[:8]:
        if not isinstance(ev, dict):
            continue
        clean_evidence.append({
            "page_number": ev.get("page_number", 0),
            "node_id": str(ev.get("node_id", "") or "")[:80],
            "quote": str(ev.get("quote", ""))[:300],
        })
    return {"answer": answer.strip(), "confidence": confidence,
            "evidence": clean_evidence,
            "stop_reason": str(stop_reason or "")[:300],
            "submitted": True}


def build_registry(conn_getter: Callable[[], sqlite3.Connection],
                   submit_sink: Callable[[dict], dict]) -> ToolRegistry:
    """构建绑定当前文档上下文的工具注册表。

    ``conn_getter`` 每次调用返回新的 DB 连接上下文管理器（避免跨轮复用
    已关闭连接）；``submit_sink`` 接收 submit_answer 的结果并持久化。
    """
    submit_spec = ToolSpec(
        name="submit_answer",
        description="终止工具：提交最终答案、证据清单与置信度，结束任务。"
                    "evidence 每条含 page_number(0起)/quote(逐字原文)/node_id"
                    "（工具返回的节点ID）；跨条款结论给多条证据。"
                    "证据不足时也必须用它如实提交（confidence=low 并说明原因）。",
        params={
            "answer": {"type": "string", "required": True},
            "confidence": {"type": "string", "required": False},
            "evidence": {"type": "array", "required": False},
            "stop_reason": {"type": "string", "required": False},
        },
        fn=submit_answer,
    )
    specs = [
        ToolSpec(
            name="get_document_info",
            description="获取文档基本信息与全部解析运行状态（判断是否已解析）",
            params={"document_id": {"type": "string", "required": True}},
            fn=lambda document_id: _document_info(conn_getter, document_id),
        ),
        ToolSpec(
            name="get_ir_summary",
            description="获取最新解析产物摘要（页数/节点数/标题列表）",
            params={"document_id": {"type": "string", "required": True}},
            fn=lambda document_id: _ir_summary(conn_getter, document_id),
        ),
        ToolSpec(
            name="search_text",
            description="全文检索合同文本（中文/条款编号/英文），返回命中页码与引文",
            params={
                "document_id": {"type": "string", "required": True},
                "query": {"type": "string", "required": True},
                "limit": {"type": "integer", "required": False,
                          "min": 1, "max": 20},
            },
            fn=lambda document_id, query, limit=8: _search_text(
                conn_getter, document_id, query, limit),
        ),
        ToolSpec(
            name="extract_fields_preview",
            description="对当前解析产物做规则字段提取（只读预览，不保存）",
            params={"document_id": {"type": "string", "required": True}},
            fn=lambda document_id: _extract_fields_preview(conn_getter, document_id),
        ),
        ToolSpec(
            name="answer_question",
            description="基于 FTS 的规则问答引擎（返回 answer/status/evidence）",
            params={
                "document_id": {"type": "string", "required": True},
                "question": {"type": "string", "required": True},
            },
            fn=lambda document_id, question: _answer_question(
                conn_getter, document_id, question),
        ),
        ToolSpec(
            name="get_clause_context",
            description="按问题聚焦取相关条款原文（付款安排/权利义务/违约责任/"
                        "跨条款解释等场景优先用它；只分析问题命中的主题，"
                        "不做全合同分析）。focus 传问题或焦点词（可含多个）",
            params={
                "document_id": {"type": "string", "required": True},
                "focus": {"type": "string", "required": True},
            },
            fn=lambda document_id, focus: _get_clause_context(
                conn_getter, document_id, focus),
            max_calls=4,
        ),
        ToolSpec(
            name="get_findings",
            description="读取该文档已保存的分析字段与核验状态",
            params={"document_id": {"type": "string", "required": True}},
            fn=lambda document_id: _get_findings(conn_getter, document_id),
        ),
        ToolSpec(
            name="run_parse",
            description="重新执行本地解析（engine 仅允许 local；云端不可由 Agent 触发）",
            params={
                "document_id": {"type": "string", "required": True},
                "engine": {"type": "string", "required": False},
            },
            fn=lambda document_id, engine="local": _run_parse(
                conn_getter, document_id, engine),
            max_calls=2,
        ),
        submit_spec,
    ]
    return ToolRegistry(specs)
