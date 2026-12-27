"""任务包3 · T3-04：语义结果的程序校验与 Evidence 可靠性。

原则：
- 展示/保存为 ``supported`` 之前，必须通过这里的校验：
  document_id / parse_run_id / node_id 必须属于**同一次解析**，引文必须能在
  对应节点原文中逐字找到（忽略空白与全半角差异），页码必须与节点一致；
- 校验失败不是"删掉就算了"，而是把条目降级为 ``ambiguous`` / ``unsupported``
  并写明原因，绝不伪造 quote、页码或坐标；
- 金额、比例、日期做形式校验；条款引用必须能解析到原文中的真实条款。
"""

from __future__ import annotations

import re
import unicodedata

from ocr_agent.analysis.clause_index import ClauseIndex
from ocr_agent.analysis.schema import EvidenceRef, SemanticItem

_DATE_RE = re.compile(r"(\d{4})\s*[年\-/]\s*(\d{1,2})\s*[月\-/]\s*(\d{1,2})\s*日?")
_RATIO_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
# "以合同总金额6735000元为基数即2020500元"：用于校验比例与换算金额是否一致
_RATIO_BASE_RE = re.compile(
    r"以合同总金额([\d,]+(?:\.\d+)?)元为基数即([\d,]+(?:\.\d+)?)元")
_AMOUNT_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)")
_CURRENCY_ALIASES = {
    "人民币": "CNY", "CNY": "CNY", "RMB": "CNY", "元": "CNY", "￥": "CNY",
    "美元": "USD", "USD": "USD", "$": "USD", "欧元": "EUR", "EUR": "EUR",
}
MAX_QUOTE_CHARS = 800


def normalize(text: str) -> str:
    """证据比对用归一化：NFKC + 去空白。"""
    if not text:
        return ""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def loose(text: str) -> str:
    """宽松比对：再忽略千分位逗号与常见句读差异。"""
    return re.sub(r"[,，]", "", normalize(text))


# ---------------------------------------------------------------------------
# 单项证据校验


def verify_evidence(index: ClauseIndex, document_id: str, parse_run_id: str,
                    evidence: EvidenceRef) -> EvidenceRef:
    """校验一条证据；返回更新后的副本（verified / problems）。"""
    problems: list[str] = []
    if document_id != index.document_id or parse_run_id != index.parse_run_id:
        problems.append("证据不属于本次解析运行（跨文档/跨 ParseRun 禁止绑定）")
    node = index.node(evidence.node_id)
    if node is None and (evidence.quote or "").strip():
        # 模型常把候选编号写错：引文能在原文逐字找到时按引文回绑真实节点
        rebound = index.find_by_quote(evidence.quote)
        if rebound is not None:
            node = rebound
            evidence.node_id = rebound.node_id
    if node is None:
        problems.append("引用的节点不存在，且引文无法在文档中定位")
    else:
        if int(evidence.page_number) != node.page:
            problems.append(
                f"页码不一致（证据 {int(evidence.page_number) + 1} 页，"
                f"节点 {node.page + 1} 页）")
        quote = (evidence.quote or "").strip()
        if not quote:
            problems.append("证据缺少原文引文")
        elif len(quote) > MAX_QUOTE_CHARS:
            problems.append(f"引文过长（> {MAX_QUOTE_CHARS} 字）")
        elif normalize(quote) not in normalize(node.text):
            rebound = index.find_by_quote(quote)
            if rebound is not None:
                node = rebound
                evidence.node_id = rebound.node_id
                evidence.page_number = rebound.page
                evidence.precision = rebound.precision or "page_only"
            else:
                problems.append("引文无法在文档原文中逐字找到")
        evidence.precision = node.precision or "page_only"
        evidence.page_number = node.page
    evidence.verified = not problems
    evidence.problems = problems
    return evidence


# ---------------------------------------------------------------------------
# 值的形式校验


def parse_amount(text: str) -> float | None:
    if not text:
        return None
    match = _AMOUNT_RE.search(text.replace("，", ","))
    if not match:
        return None
    try:
        return float(match.group(1).replace(",", ""))
    except ValueError:
        return None


def parse_percent(text: str) -> float | None:
    match = _RATIO_RE.search(text or "")
    return float(match.group(1)) if match else None


def parse_date(text: str) -> tuple[int, int, int] | None:
    match = _DATE_RE.search(text or "")
    if not match:
        return None
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def currency_code(text: str) -> str | None:
    for alias, code in _CURRENCY_ALIASES.items():
        if alias in (text or ""):
            return code
    return None


def check_structured(item: SemanticItem) -> list[str]:
    """金额/比例/日期的形式一致性校验。"""
    problems: list[str] = []
    structured = item.structured or {}
    amount = structured.get("amount")
    if isinstance(amount, dict):
        amount_text = str(amount.get("text") or "")
        if parse_amount(amount_text) is None:
            problems.append("金额缺少可识别的数字形式")
        declared = amount.get("currency")
        inferred = currency_code(amount_text) or currency_code(item.value or "")
        if declared and inferred and declared != inferred:
            problems.append(f"金额币种与原文不一致（声明 {declared}，原文 {inferred}）")
    ratio = structured.get("ratio")
    if ratio is not None:
        percent = parse_percent(str(ratio)) if not isinstance(ratio, (int, float)) \
            else float(ratio)
        if percent is None:
            problems.append("比例无法解析为百分数")
        elif not 0 < percent <= 100:
            problems.append(f"比例超出 0–100% 范围: {percent}")
        else:
            quotes = " ".join(ev.quote for ev in item.evidence)
            if "%" not in quotes and "％" not in quotes:
                problems.append("比例在原文证据中没有百分号，疑似推断值")
            base_match = _RATIO_BASE_RE.search(item.value or "")
            if base_match:
                try:
                    base = float(base_match.group(1).replace(",", ""))
                    derived = float(base_match.group(2).replace(",", ""))
                except ValueError:
                    base = derived = None
                if base is not None and derived is not None:
                    expected = base * percent / 100.0
                    if abs(expected - derived) > max(1.0, abs(expected) * 0.001):
                        problems.append(
                            "比例与换算金额不一致"
                            f"（{percent:g}% × {base:,.0f} = {expected:,.0f}，"
                            f"原文写 {derived:,.0f}）")
    for key in ("start_date", "end_date"):
        value = structured.get(key)
        if value and parse_date(str(value)) is None:
            problems.append(f"{key} 不是可识别的日期")
    start, end = structured.get("start_date"), structured.get("end_date")
    if start and end:
        begin, finish = parse_date(str(start)), parse_date(str(end))
        if begin and finish and begin > finish:
            problems.append("起止日期顺序颠倒")
    for key in ("deadline", "condition", "exception"):
        value = structured.get(key)
        if value is not None and not isinstance(value, (str, list, dict)):
            problems.append(f"{key} 类型非法")
    return problems


def check_references(item: SemanticItem, index: ClauseIndex) -> list[str]:
    """条款引用必须能解析到原文真实条款。"""
    problems = []
    for ref in item.refs:
        if index.resolve_reference(ref) is None:
            problems.append(f"引用的条款在原文中未找到: {ref}")
    return problems


# ---------------------------------------------------------------------------
# 条目级校验（证据 + 值 + 状态降级）


def verify_item(item: SemanticItem, index: ClauseIndex) -> SemanticItem:
    """就地校验并降级；返回同一条目（便于链式使用）。"""
    verified_evidence: list[EvidenceRef] = []
    dropped = 0
    dropped_problems: list[str] = []
    for evidence in item.evidence:
        checked = verify_evidence(index, index.document_id, index.parse_run_id,
                                  evidence)
        if checked.verified:
            verified_evidence.append(checked)
        else:
            dropped += 1
            dropped_problems.extend(checked.problems)
    item.evidence = verified_evidence
    if dropped:
        detail = "；".join(sorted(set(dropped_problems))[:3])
        item.notes.append(f"{dropped} 条证据未通过程序校验，已剔除（{detail}）")

    # 没有任何通过校验的证据：确定性结论不成立（先于值/格式校验）
    if item.status in ("supported", "conflicting") and not item.evidence:
        item.status = "unsupported"
        item.notes.append("没有通过校验的原文证据，不能作为确定性结论")

    # 引用校验（不致命，但降低确定性）
    ref_problems = check_references(item, index)
    if ref_problems:
        item.notes.extend(ref_problems)
        if item.status == "supported":
            item.status = "ambiguous"

    # 值的原文对应校验：确定性结论必须能在证据里找到该值
    if item.status == "supported" and item.value:
        if not any(loose(item.value) and loose(item.value) in loose(ev.quote)
                   for ev in item.evidence):
            item.notes.append("结论值无法在证据引文中找到（疑似概括或改写）")
            item.status = "ambiguous"

    structured_problems = check_structured(item)
    if structured_problems:
        item.notes.extend(structured_problems)
        if item.status == "supported":
            item.status = "ambiguous"

    return item


def verify_result(result, index: ClauseIndex) -> list[str]:
    """校验整份结果；返回阻断性问题（空 = 全部可追溯）。"""
    fatal: list[str] = []
    for item in result.items:
        verify_item(item, index)
        for evidence in item.evidence:
            if not evidence.verified:  # 理论上不应出现
                fatal.append(f"{item.key} 存在未校验证据 {evidence.node_id}")
    return fatal
