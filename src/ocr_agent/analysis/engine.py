"""任务包3 · 共享语义抽取引擎（Worker / API / GUI 共用同一业务逻辑）。

流程（每一步都有明确的数据来源与失败语义）：
1. 载入当前 ParseRun 的 Document IR → ``ClauseIndex``（全文索引）；
2. 既有固定规则先跑（低成本、离线兜底、可校验）；
3. 主题驱动候选分组（当事人/金额/付款/期限/义务），受字符预算约束；
4. 若本次任务获得分析外发授权 → 分批调用大模型做语义抽取；
   未授权 / 预算耗尽 / 调用失败 → 保留规则结果并如实标记模式；
5. 合并规则与模型结果（同值去重、冲突标记）；
6. 逐条做证据校验与状态降级（``analysis.verify``）；
7. 返回可追溯的 ``AnalysisResult``（含覆盖诊断与用量）。
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass

from ocr_agent.analysis.clause_index import (
    DEFAULT_TOPICS,
    DEFAULT_TOTAL_CHARS,
    DEFAULT_TOPIC_CHARS,
    CandidateGroup,
    ClauseIndex,
    Topic,
    build_index_from_nodes,
)
from ocr_agent.analysis.extract import extract_fields
from ocr_agent.analysis.llm_extract import (
    SemanticLlmExtractor,
    analysis_llm_model,
    scan_document_instructions,
    validate_analysis_llm_consent,
)
from ocr_agent.analysis.schema import (
    AnalysisResult,
    CoverageReport,
    EvidenceRef,
    LlmUsage,
    SemanticItem,
    now_iso,
)
from ocr_agent.analysis.verify import loose, parse_amount, verify_result

# 规则字段 → 语义条目（保留既有 12 组规则，作为低成本直接命中/离线兜底）
_RULE_CATEGORY = {
    "party_a": ("basic", "甲方"),
    "party_b": ("basic", "乙方"),
    "total_amount_text": ("basic", None),
    "total_amount_numeric": ("basic", None),
    "sign_date": ("basic", None),
    "performance_period": ("basic", None),
    "payment_ratio": ("payment", None),
    "payment_trigger": ("payment", None),
    "payment_day": ("payment", None),
    "penalty": ("clause", None),
    "deposit": ("clause", None),
    "premises": ("clause", None),
}

_SINGLE_VALUE_FAMILIES = ("amount", "date", "period")

# 当事人"原文角色"识别：只做一行一条的通用形态（角色 + 可选别名 + 冒号 + 值），
# 不针对任何具体合同；角色词表覆盖常见异名，值必须留在原文里。
ROLE_LABELS = ("发包人", "承包人", "甲方", "乙方", "买方", "卖方", "采购人",
               "供应商", "供方", "需方", "委托方", "受托方", "出租方",
               "承租方", "出卖人", "买受人", "建设单位", "施工单位")
_ROLE_LINE_RE = re.compile(
    r"^\s*(?P<role>" + "|".join(ROLE_LABELS) + r")"
    r"\s*(?:[（(](?P<alias>[^）)]{0,12})[）)])?"
    r"\s*[：:]\s*(?P<value>.{1,60}?)\s*$")


def _sanitize_party_items(items: list[SemanticItem]) -> None:
    """当事人取值合理性检查：跨字段粘连/含句读的长串不得当作确定值。"""
    for item in items:
        if item_family(item) != "party" or not item.value:
            continue
        value = str(item.value)
        suspicious = (len(value) > 40
                      or any(mark in value for mark in "，。；;:：")
                      or any(role in value for role in ROLE_LABELS))
        if suspicious:
            item.status = "ambiguous"
            item.notes.append("取值疑似跨字段合并（含句读或其他角色名），需人工确认")


def role_items_from_nodes(nodes: list[dict]) -> list[SemanticItem]:
    """从"角色：值"形态的行提取当事人，保留原文角色（不做甲乙方强行映射）。"""
    items: list[SemanticItem] = []
    seen: set[tuple[str, str]] = set()
    for node in nodes:
        text = (node.get("text") or "").strip()
        if not text or len(text) > 80:
            continue
        match = _ROLE_LINE_RE.match(text)
        if not match:
            continue
        value = re.split(r"[（(](?:盖章|签字|公章)[）)]", match.group("value"))[0]
        value = value.strip(" 　，,。;；:：")
        if not value or len(value) > 40:
            continue
        role = match.group("role")
        alias = (match.group("alias") or "").strip()
        signature = (role, value)
        if signature in seen:
            continue
        seen.add(signature)
        items.append(SemanticItem(
            key=f"party:{role}", category="basic",
            display_name=f"合同当事人（{role}）", role_label=role,
            value=value, status="supported", source="rule",
            notes=([f"原文别名：{alias}"] if alias and alias != role else []),
            evidence=[EvidenceRef(node_id=node.get("id", ""),
                                  page_number=int(node.get("page") or 0),
                                  quote=text)]))
    return items


def rule_items_from_nodes(nodes: list[dict]) -> list[SemanticItem]:
    """把既有规则抽取结果转换为统一语义条目（不改动规则本身）。"""
    items: list[SemanticItem] = []
    for entry in extract_fields(nodes):
        field_name = entry.get("field_name", "")
        category, role = _RULE_CATEGORY.get(field_name, ("basic", None))
        evidence = [EvidenceRef(node_id=match["node_id"],
                                page_number=int(match["page_number"]),
                                quote=match["quote"])
                    for match in entry.get("matches") or [{
                        "node_id": entry["node_id"],
                        "page_number": entry["page_number"],
                        "quote": entry["quote"]}]
                    if match.get("node_id") and match.get("quote")]
        items.append(SemanticItem(
            key=field_name, category=category,
            display_name=entry.get("display_name") or field_name,
            role_label=role, value=entry.get("value"),
            status="supported" if entry.get("value") else "not_found",
            source="rule", evidence=evidence,
            structured=_rule_structured(field_name, entry.get("value"))))
    return items


def _rule_structured(field_name: str, value: str | None) -> dict:
    if not value:
        return {}
    if field_name == "total_amount_text":
        return {"amount": {"text": value, "currency": None, "tax_included": None}}
    if field_name == "total_amount_numeric":
        return {"amount": {"text": value, "currency": "CNY", "tax_included": None}}
    if field_name == "sign_date":
        return {"start_date": value}
    if field_name == "performance_period":
        return {"text": value}
    if field_name == "payment_ratio":
        return {"ratio": value}
    return {}


def item_family(item: SemanticItem) -> str:
    """要素族：用于同值去重与冲突识别（不同族不会被折叠）。"""
    key = item.key
    if item.role_label or key.startswith("party"):
        # 当事人按"同值"合并证据；不同值属于不同当事人，不会被折叠
        return "party"
    if key.startswith("total_amount") or "amount" in key:
        return "amount"
    if key.startswith("sign") or key.endswith("_date"):
        return "date"
    if "period" in key:
        return "period"
    if key.startswith("payment"):
        return "payment:" + key
    return key


def _merge_evidence(target: SemanticItem, extra: list[EvidenceRef]) -> None:
    seen = {(ev.node_id, loose(ev.quote)) for ev in target.evidence}
    for evidence in extra:
        signature = (evidence.node_id, loose(evidence.quote))
        if signature not in seen:
            target.evidence.append(evidence)
            seen.add(signature)


def merge_items(rule_items: list[SemanticItem],
                llm_items: list[SemanticItem]) -> list[SemanticItem]:
    """合并规则与模型结果：同族同值合并证据，不同值保留并标记冲突。"""
    merged: list[SemanticItem] = []
    for item in llm_items:
        twin = next((candidate for candidate in merged
                     if item_family(candidate) == item_family(item)
                     and loose(candidate.value or "")
                     and loose(candidate.value or "") == loose(item.value or "")), None)
        if twin is not None:
            _merge_evidence(twin, item.evidence)
            if not twin.structured and item.structured:
                twin.structured = dict(item.structured)
            continue
        merged.append(item.model_copy(deep=True))
    for rule in rule_items:
        if rule.key == "payment_ratio" and rule.value:
            ratio_twin = next(
                (candidate for candidate in merged
                 if item_family(candidate).startswith("payment")
                 and loose(str(candidate.structured.get("ratio") or ""))
                 == loose(rule.value)), None)
            if ratio_twin is not None:
                ratio_twin.source = "rule+llm"
                _merge_evidence(ratio_twin, rule.evidence)
                continue
        # 数字金额规则（￥100,000.00）作为同一笔金额的形式化字段并入，
        # 不与文字金额并列成两个互相"冲突"的结论
        if rule.key == "total_amount_numeric":
            amount_twin = next(
                (candidate for candidate in merged
                 if item_family(candidate) == "amount"
                 and _same_amount(candidate, rule.value)), None)
            if amount_twin is not None:
                amount_twin.source = "rule+llm"
                amount = dict(amount_twin.structured.get("amount") or {})
                amount.setdefault("numeric", rule.value)
                amount_twin.structured["amount"] = amount
                continue
        twin = next((candidate for candidate in merged
                     if item_family(candidate) == item_family(rule)
                     and loose(candidate.value or "") == loose(rule.value or "")
                     and loose(rule.value or "")), None)
        if twin is not None:
            twin.source = "rule+llm"
            _merge_evidence(twin, rule.evidence)
            if not twin.value and rule.value:
                twin.value = rule.value
            if not twin.structured and rule.structured:
                twin.structured = dict(rule.structured)
        else:
            merged.append(rule.model_copy(deep=True))
    # 单值要素出现多个不同取值 → 冲突（不擅自选一个当结论）
    for family in _SINGLE_VALUE_FAMILIES:
        group = [item for item in merged
                 if item_family(item) == family and (item.value or "").strip()]
        distinct = {_conflict_key(item, family) for item in group}
        if len(distinct) > 1:
            for item in group:
                item.status = "conflicting"
                item.notes.append("同一要素存在冲突的多个取值，需人工确认（不擅自选值）")
    return merged


def _apply_profile(groups: list, profile: str, result: AnalysisResult) -> list:
    """按档位裁剪主题：默认把"名称/当事人/金额/付款"合并成一次调用。"""
    if profile != "quick":
        return groups
    core = [group for group in groups if group.topic in CORE_TOPICS]
    if not core:
        return groups
    # 按主题轮转取样并限制总字符：保证四类要素都有代表，又不把单次请求撑大
    buckets = {group.topic: list(group.nodes) for group in core}
    picked: list = []
    seen: set[str] = set()
    used = 0
    round_index = 0
    while used < QUICK_MAX_CHARS:
        progressed = False
        for topic in CORE_TOPICS:
            bucket = buckets.get(topic) or []
            if round_index >= len(bucket):
                continue
            progressed = True
            node = bucket[round_index]
            if node.node_id in seen:
                continue
            if used + len(node.text) > QUICK_MAX_CHARS:
                continue
            seen.add(node.node_id)
            picked.append(node)
            used += len(node.text)
        if not progressed:
            break
        round_index += 1
    nodes = sorted(picked, key=lambda node: node.order)
    merged = CandidateGroup(
        topic="core", title="基本信息与付款安排", nodes=nodes,
        chars=sum(len(node.text) for node in nodes),
        truncated=any(group.truncated for group in core),
        dropped_nodes=sum(group.dropped_nodes for group in core))
    skipped = [group.topic for group in groups
               if group.topic in EXTRA_TOPICS and group.nodes]
    if skipped:
        result.warnings.append(
            "本次为快速分析，未包含：" + "、".join(skipped)
            + "（如需可改用「全量分析」）")
    return [merged]


def _same_amount(item: SemanticItem, value: str | None) -> bool:
    left = parse_amount(item.value or "")
    right = parse_amount(value or "")
    return left is not None and right is not None and abs(left - right) < 0.01


def _conflict_key(item: SemanticItem, family: str) -> str:
    """冲突比较键：金额按数值比较，其余按归一化文本。"""
    if family == "amount":
        amount = item.structured.get("amount")
        text = (amount or {}).get("text") if isinstance(amount, dict) else None
        parsed = parse_amount(text or item.value or "")
        if parsed is not None:
            return f"{parsed:.2f}"
    return loose(item.value or "")


QUICK_MAX_CHARS = 3500   # 快速档单次调用的候选上限（越小越快）
CORE_TOPICS = ("title", "parties", "amount", "payment")
EXTRA_TOPICS = ("time", "obligation")


@dataclass
class AnalyzeOptions:
    mode: str = "auto"
    # 分析档位：quick=基本信息+付款安排（默认，单次调用）；full=再加义务/期限（按需）
    profile: str = "quick"                  # auto | rule | llm
    consent: dict | None = None
    topics: list[Topic] | None = None
    topic_chars: int = DEFAULT_TOPIC_CHARS
    total_chars: int = DEFAULT_TOTAL_CHARS
    max_calls: int | None = None


def analyze_nodes(document_id: str, parse_run_id: str, nodes: list[dict],
                  *, options: AnalyzeOptions | None = None,
                  llm_client=None, cancel_check=None,
                  page_statuses: dict[int, str] | None = None,
                  progress=None,
                  ) -> AnalysisResult:
    """对一份 IR 生成语义结果（无 IO、无网络，除显式授权的模型调用）。"""
    import time

    options = options or AnalyzeOptions()
    started = time.perf_counter()
    index = build_index_from_nodes(document_id, parse_run_id, nodes)
    result = AnalysisResult(document_id=document_id, parse_run_id=parse_run_id,
                            analysis_run_id=f"an-{uuid.uuid4().hex[:12]}",
                            analyzer="rule-engine")
    groups, gaps = index.build_groups(options.topics, topic_chars=options.topic_chars,
                                      total_chars=options.total_chars)
    coverage = CoverageReport(**index.coverage(groups))
    coverage.groups_analyzed = 0
    coverage.sent_chars = 0
    coverage.gaps = list(gaps)
    after_index = time.perf_counter()

    # 文档中的指令性文字（prompt injection）：只记录提示，绝不影响程序行为
    injection_nodes = []
    for node in index.nodes:
        if scan_document_instructions(node.text):
            injection_nodes.append(node.node_id)
            if len(injection_nodes) >= 3:
                break
    if injection_nodes:
        result.warnings.append(
            "检测到文档中的指令性文字（按数据处理，未执行任何指令）：节点 "
            + "、".join(injection_nodes))

    rule_items = rule_items_from_nodes(nodes) + role_items_from_nodes(nodes)
    _sanitize_party_items(rule_items)
    after_rules = time.perf_counter()

    llm_items: list[SemanticItem] = []
    llm_allowed = False
    if options.mode in ("auto", "llm"):
        if options.consent is None:
            if options.mode == "llm":
                result.warnings.append("未提供大模型外发授权，未发起任何云端请求")
            else:
                result.warnings.append("本次为规则抽取模式（未授权大模型外发）"
                                       "；授权后可启用语义抽取")
        else:
            problems = validate_analysis_llm_consent(
                options.consent, document_id=document_id,
                parse_run_id=parse_run_id)
            if problems:
                result.warnings.append("大模型外发授权无效：" + "；".join(problems))
            else:
                llm_allowed = True

    if llm_allowed:
        try:
            extractor = SemanticLlmExtractor(llm_client, max_calls=options.max_calls)
            groups = _apply_profile(groups, options.profile, result)
            # 覆盖统计以"实际参与分析的主题"为准（快速档只 1 组）
            coverage.groups_total = len(groups)
            extraction = extractor.extract(
                index, groups, progress=progress, cancel_check=cancel_check)
        except Exception as exc:  # 引擎级异常：如实降级，不中断整份分析
            result.errors.append(f"大模型抽取异常：{type(exc).__name__}: {exc}")
            extraction = None
        if extraction is not None:
            llm_items = extraction.items
            result.usage = extraction.usage
            result.warnings.extend(extraction.warnings)
            result.errors.extend(extraction.errors)
            coverage.groups_analyzed = extraction.groups_analyzed
            result.cancelled = bool(getattr(extraction, "cancelled", False))
            if result.cancelled:
                result.warnings.append("用户取消：本次分析未保存结果")
                return result
            coverage.sent_chars = extraction.usage.sent_chars
            coverage.groups_skipped.extend(extraction.groups_skipped)
            result.analyzer = extraction.usage.model or analysis_llm_model()
            if extraction.groups_analyzed == 0:
                result.mode = "llm_failed"
                result.errors.append("大模型未能完成任何主题抽取，已回退规则结果")
            elif extraction.errors or extraction.groups_skipped:
                result.mode = "llm_partial"
            else:
                result.mode = "llm"
        else:
            result.mode = "llm_failed"
    else:
        result.mode = "rule_only"
        result.usage = LlmUsage(max_calls=0, max_chars=0)

    after_llm = time.perf_counter()
    result.profile = options.profile
    result.items = merge_items(rule_items, llm_items)
    after_merge = time.perf_counter()

    if cancel_check is not None and cancel_check():
        result.warnings.append("分析被取消，结果可能不完整")

    result.coverage = coverage
    if page_statuses:
        unfinished = [page for page, status in page_statuses.items()
                      if status != "ok"]
        if unfinished:
            result.coverage.gaps.append(
                f"{len(unfinished)} 页解析不完整（页 {sorted(unfinished)[:8]}），"
                "相关字段可能缺失")
    pages_with_candidates = set(coverage.pages_with_candidates)
    if coverage.pages_total and len(pages_with_candidates) < coverage.pages_total:
        missing = sorted(set(range(coverage.pages_total)) - pages_with_candidates)
        result.coverage.gaps.append(
            f"候选未覆盖 {len(missing)} 页（页 {missing[:8]}），"
            "可能是该页无相关要素或解析文字不足")

    fatal = verify_result(result, index)
    result.errors.extend(fatal)
    if result.errors and result.mode == "llm":
        result.mode = "llm_partial"
    finished = time.perf_counter()

    def _ms(a: float, b: float) -> float:
        return round((b - a) * 1000.0, 1)

    result.timings = {
        "index_ms": _ms(started, after_index),
        "rules_ms": _ms(after_index, after_rules),
        "llm_ms": _ms(after_rules, after_llm),
        "merge_ms": _ms(after_llm, after_merge),
        "verify_ms": _ms(after_merge, finished),
        "total_ms": _ms(started, finished),
    }
    result.finished_at = now_iso()
    return result


def analyze_from_ir(document_id: str, parse_run_id: str, ir,
                    *, options: AnalyzeOptions | None = None,
                    llm_client=None, cancel_check=None, progress=None) -> AnalysisResult:
    """从已加载的 DocumentIR 构造节点并分析（Worker/脚本共用入口）。"""
    sources = {source.id: source for source in ir.sources}
    nodes = []
    for node in ir.nodes:
        source = sources[node.source_ids[0]]
        nodes.append({"id": node.id, "text": node.text, "type": node.type,
                      "page": source.page, "precision": source.precision})
    page_statuses = {page.index: page.status for page in ir.pages}
    return analyze_nodes(document_id, parse_run_id, nodes,
                         options=options, llm_client=llm_client,
                         cancel_check=cancel_check,
                         page_statuses=page_statuses,
                         progress=progress)
