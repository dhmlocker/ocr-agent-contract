"""GUI 富文本渲染共享工具：HTML 转义、结构化表格、逐页识别结果 HTML。

所有动态文本经 HTML 转义；不引用任何外部资源。

任务包2（T2-05）展示约定：
- 页状态用可读中文区分「解析成功 / 空页 / 未识别（待 OCR） / 识别失败 / 未解析」；
- 质量提示（空页、云端未返回、表格结构不完整等）以一行小字显示在页标题下；
- 只有解析阶段**已核实**的块坐标才提供「在原文中定位」链接，其余只做页级同步；
- 技术参数与原始 JSON 不进主界面。
"""

from __future__ import annotations

import html as _html
import re

STATUS_TEXT = {
    "ok": "解析成功",
    "ocr_pending": "未识别（待 OCR）",
    "failed": "识别失败",
}
ORIGIN_TEXT = {
    "native": "原生文字层",
    "cloud": "云端解析",
    "ocr": "本地 OCR",
}


def esc(value) -> str:
    return _html.escape(str(value))


def page_status_text(status: str, has_text: bool) -> str:
    """页状态的中文表述（空页与失败必须区分，不能都写成"成功"）。"""
    status = str(status or "")
    if status == "ok":
        return "解析成功" if has_text else "空页（未识别到文字）"
    if status in STATUS_TEXT:
        return STATUS_TEXT[status]
    return f"未解析（{status or '无记录'}）"


def _table_column_widths(table: dict) -> list[int]:
    """按各列文本长度分配列宽：避免宽表被挤成竖排碎片，同时限制总宽。"""
    columns = max(1, int(table.get("columns") or 1))
    widths: list[float] = []
    for col in range(columns):
        lengths = [len(str(cell.get("text") or ""))
                   for cell in table.get("cells") or []
                   if int(cell.get("col", -1)) == col]
        longest = min(max(max(lengths or [4]), 4), 28)
        widths.append(76.0 + longest * 5.5)
    total = sum(widths)
    if total < 780:
        widths = [width * 780.0 / total for width in widths]
    elif total > 1400:
        widths = [width * 1400.0 / total for width in widths]
    return [max(64, int(round(width))) for width in widths]


def table_html(table: dict, *, cell_href_builder=None) -> str:
    """IR 结构化表格 → Qt 富文本 HTML（rowspan/colspan、合理列宽/换行）。

    ``cell_href_builder(cell) -> str | None``：为每个单元格生成内部链接
    （表格单元格定位）；不提供时输出纯表格。链接只包住单元格文字。
    """
    occupied: set[tuple[int, int]] = set()
    grid = {(c["row"], c["col"]): c for c in table["cells"]}
    widths = _table_column_widths(table)
    total_width = sum(widths)
    rows: list[str] = []
    for r in range(table["rows"]):
        cells: list[str] = []
        for c in range(table["columns"]):
            if (r, c) in occupied:
                continue
            cell = grid.get((r, c))
            col_span = 1
            if cell is None:
                cells.append(f'<td width="{widths[c] if c < len(widths) else 90}"></td>')
                continue
            row_span = max(1, int(cell.get("row_span", 1)))
            col_span = max(1, int(cell.get("col_span", 1)))
            cell_width = sum(widths[c:min(c + col_span, len(widths))]) or 90
            attrs = f' width="{cell_width}"'
            if row_span > 1:
                attrs += f' rowspan="{row_span}"'
            if col_span > 1:
                attrs += f' colspan="{col_span}"'
            text = esc(cell["text"]).replace("\n", "<br>")
            if cell_href_builder is not None:
                href = cell_href_builder(cell)
                if href:
                    text = (f"<a href='{esc(href)}' "
                            f"style='text-decoration:none; color:#1f2937;'>"
                            f"{text}</a>")
            cells.append(f"<td{attrs}>{text}</td>")
            for dr in range(row_span):
                for dc in range(col_span):
                    occupied.add((r + dr, c + dc))
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return (f'<table width="{total_width}" border="1" cellspacing="0" '
            'cellpadding="5" style="line-height:1.5;">'
            + "".join(rows) + "</table>")


def page_nav_html(pages: list[int], current_page: int) -> str:
    """页码导航（从识别结果定位任意原文页）：当前页加粗，其余为内部链接。

    ``pages`` 为 0 起页索引列表；链接 href 使用 1 起页码（compare-page:N）。
    """
    if not pages:
        return ""
    links = []
    for p in pages:
        label = f"第 {p + 1} 页"
        if p == current_page:
            links.append(f"<b>{label}</b>")
        else:
            links.append(f'<a href="compare-page:{p + 1}">{label}</a>')
    return "<p><small>页码导航：" + " · ".join(links) + "</small></p>"


def quality_line_html(result: dict) -> str:
    """文档级质量行：坐标是否可用于精确跳转、哪些页/表有提示。"""
    quality = result.get("quality") or {}
    if not isinstance(quality, dict):
        return ""
    coordinate = quality.get("coordinate") or {}
    status = str(coordinate.get("status") or "unverified")
    if status == "verified":
        coord_text = "原文坐标已核实（检索命中可直接高亮）"
    else:
        coord_text = "原文坐标未核实（仅按页码定位）"
    parts = [coord_text]
    pages_with_notes = quality.get("pages_with_notes") or []
    if pages_with_notes:
        listed = "、".join(str(int(p) + 1) for p in pages_with_notes[:6])
        more = "等" if len(pages_with_notes) > 6 else ""
        parts.append(f"有提示的页：第 {listed} 页{more}")
    partial = quality.get("tables_partial") or []
    if partial:
        parts.append(f"结构不完整的表格 {len(partial)} 个")
    missing = int(quality.get("missing_blocks") or 0)
    if missing:
        parts.append(f"上游 {missing} 个文本块未进入结果（见日志）")
    return "<p><small>" + esc(" · ".join(parts)) + "</small></p>"


def doc_summary_html(result: dict) -> str:
    """解析结果的文档级状态行：区分"成功有文字 / 成功无文字 / 部分完成"。"""
    pages = result.get("pages") or {}
    if not pages:
        return ""
    ok = sum(1 for info in pages.values()
             if isinstance(info, dict) and info.get("status") == "ok")
    empty = sum(1 for info in pages.values()
                if isinstance(info, dict) and info.get("status") == "ok"
                and not (info.get("text") or "").strip())
    chars = sum(len((info or {}).get("text") or "") for info in pages.values())
    text_note = f"文字共 {chars:,} 字" if chars else "无有效文字"
    status = str(result.get("parse_status") or "-")
    if status == "completed":
        status_note = "解析成功"
    elif status == "partial":
        status_note = f"解析部分完成（{ok}/{len(pages)} 页成功）"
    else:
        status_note = f"解析状态 {status}"
    engine = str(result.get("engine") or "")
    parts = [f"<b>{esc(status_note)}</b>", text_note,
             f"{ok}/{len(pages)} 页成功"]
    if empty:
        parts.append(f"空页 {empty} 页")
    if engine:
        parts.append(f"引擎 {esc(engine)}")
    return "<p><small>" + " · ".join(parts) + "</small></p>"


SEMANTIC_TEXT = {
    "supported": "原文支持",
    "ambiguous": "依据模糊",
    "conflicting": "存在冲突",
    "not_found": "未找到依据",
    "unsupported": "缺少可核验原文",
    "pending": "待定",
}

CONFIDENCE_TEXT = {
    "high": "高",
    "medium": "中",
    "low": "低",
}

STATUS_COLOR = {
    "supported": "#2e8b57",
    "ambiguous": "#8a6d1f",
    "conflicting": "#8a1f1f",
    "not_found": "#777777",
    "unsupported": "#8a4b1f",
    "pending": "#555555",
}

CATEGORY_TEXT = {
    "basic": "基础信息",
    "payment": "付款安排",
    "clause": "条款语义",
}

MODE_TEXT = {
    "rule_only": "规则抽取（未使用大模型）",
    "llm": "规则 + 大模型语义抽取",
    "llm_partial": "规则 + 大模型（部分主题未完成）",
    "llm_failed": "大模型抽取失败，仅规则结果",
}


# ---------------------------------------------------------------------------
# 任务包5 定向收尾：结论可信度分流（可核验 / 待核实）
# ---------------------------------------------------------------------------

_MONEY_BASE_RE = re.compile(
    r"以合同总金额([\d,]+(?:\.\d+)?)元为基数即([\d,]+(?:\.\d+)?)元")
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[%％]")


def _payload(finding: dict) -> dict:
    payload = finding.get("payload")
    return payload if isinstance(payload, dict) else {}


def _value_of(finding: dict) -> str:
    payload = _payload(finding)
    value = payload.get("value")
    if value in (None, ""):
        value = finding.get("value")
    return str(value).strip() if value not in (None, "") else ""


def _label_of(finding: dict) -> str:
    payload = _payload(finding)
    name = str(payload.get("display_name") or finding.get("field_name") or "未命名条目")
    role = payload.get("role_label")
    if role and str(role) not in name:
        return f"{name}（{role}）"
    return name


def _number(text: str) -> float | None:
    try:
        return float(str(text).replace(",", ""))
    except (TypeError, ValueError):
        return None


def numeric_problems(finding: dict) -> list[str]:
    """金额/比例/日期的明显不一致（只做可判定的检查，不猜值）。"""
    problems: list[str] = []
    value = _value_of(finding)
    structured = _payload(finding).get("structured") or {}
    if not isinstance(structured, dict):
        return problems

    ratio = structured.get("ratio")
    percent: float | None = None
    if isinstance(ratio, (int, float)):
        percent = float(ratio)
    elif isinstance(ratio, str):
        match = _PERCENT_RE.search(ratio)
        if match:
            percent = float(match.group(1))

    base_match = _MONEY_BASE_RE.search(value)
    if percent is not None and base_match:
        base = _number(base_match.group(1))
        derived = _number(base_match.group(2))
        if base is not None and derived is not None:
            expected = base * percent / 100.0
            if abs(expected - derived) > max(1.0, abs(expected) * 0.001):
                problems.append(
                    "比例与换算金额不一致"
                    f"（{percent:g}% × {base:,.0f} = {expected:,.0f}，"
                    f"原文写 {derived:,.0f}）")

    amount = structured.get("amount")
    if isinstance(amount, dict):
        amount_text = str(amount.get("text") or "").strip()
        # 金额字段里只有比例、没有可识别金额 → 不能当成确定金额展示
        if (amount_text and ("%" in amount_text or "％" in amount_text)
                and "元" not in amount_text and "￥" not in amount_text
                and "币" not in amount_text
                and not re.search(r"\d[\d,]{2,}", amount_text)):
            problems.append("金额字段只有比例，缺少实际金额")

    if isinstance(ratio, str) and ratio.strip() and not _PERCENT_RE.search(ratio):
        if not re.search(r"[万亿千]分之", value):
            problems.append("比例缺少百分号或分数单位")

    return problems


def finding_trust(finding: dict) -> tuple[bool, str]:
    """返回 (是否可核验, 待核实原因)。

    可核验 = 状态为 supported、有原文证据、且未检出明显数值/格式矛盾。
    其余情况一律不进入普通结果，避免把不确定内容当成事实。
    """
    payload = _payload(finding)
    status = str(finding.get("semantic_status") or payload.get("status") or "pending")
    problems: list[str] = []
    if status != "supported":
        problems.append(SEMANTIC_TEXT.get(status, "依据不足"))
    if not finding.get("evidence_records"):
        problems.append("缺少原文证据")
    problems.extend(numeric_problems(finding))
    unique = list(dict.fromkeys(problems))
    return (not unique), "；".join(unique)


def _is_not_found_without_value(finding: dict) -> bool:
    status = str(finding.get("semantic_status")
                 or _payload(finding).get("status") or "pending")
    return status == "not_found" and not _value_of(finding)


def summarize_findings(findings: list[dict]) -> dict[str, int]:
    """提取项 / 可核验项 / 待核实项 / 未找到项（供状态条与高级详情）。"""
    counts = {"extracted": len(findings), "verified": 0,
              "pending": 0, "not_found": 0}
    for finding in findings:
        verified, _reason = finding_trust(finding)
        if verified:
            counts["verified"] += 1
        elif _is_not_found_without_value(finding):
            counts["not_found"] += 1
        else:
            counts["pending"] += 1
    return counts


def _readable(text: str, width: int = 52) -> str:
    """把长条款拆成可阅读的短句行（只换行，不改字）。"""
    raw = str(text or "").strip()
    if not raw:
        return ""
    lines: list[str] = []
    for segment in re.split(r"(?<=[。；;！？!?])", raw):
        segment = segment.strip()
        if not segment:
            continue
        if len(segment) <= width * 1.6:
            lines.append(esc(segment))
            continue
        buffer = ""
        for piece in re.split(r"(?<=[，,、])", segment):
            if buffer and len(buffer) + len(piece) > width:
                lines.append(esc(buffer))
                buffer = piece
            else:
                buffer += piece
        if buffer:
            lines.append(esc(buffer))
    return "<br>".join(line for line in lines if line)


def _meta_lines(payload: dict, value: str) -> list[str]:
    """条件/时限/例外等短信息按独立行展示（去重、不重复值）。"""
    structured = payload.get("structured") or {}
    if not isinstance(structured, dict):
        return []
    seen = {value}
    lines: list[str] = []
    amount = structured.get("amount")
    if isinstance(amount, dict):
        amount_text = str(amount.get("text") or "").strip()
        if amount_text and amount_text not in seen:
            seen.add(amount_text)
            lines.append("金额：" + _readable(amount_text, 40))
    for key, label in (("ratio", "比例"), ("condition", "条件"),
                       ("deadline", "时限"), ("exception", "例外"),
                       ("start_date", "起始"), ("end_date", "截止")):
        item = structured.get(key)
        if not isinstance(item, str) or not item.strip():
            continue
        text = item.strip()
        if text in seen:
            continue
        seen.add(text)
        lines.append(f"{label}：" + _readable(text, 60))
    return lines


def _first_evidence_link(finding: dict, body: str,
                         available_run_id: str | None = None) -> str:
    """有证据时整条可点击定位；跨解析运行时只给页级链接，不复用旧节点 ID。

    证据所属解析运行与当前展示结果不一致时，节点 ID 可能指向别的内容：
    此时仍按证据页码跳页（界面状态栏说明仅页级定位），但不做块级高亮。
    """
    for evidence in (finding.get("evidence_records") or [])[:1]:
        try:
            page = int(evidence.get("page_number", 0)) + 1
        except (TypeError, ValueError):
            continue
        evidence_run = str(evidence.get("parse_run_id") or "")
        stale = bool(available_run_id and evidence_run
                     and evidence_run != available_run_id)
        node_id = "" if stale else ((evidence.get("source_ids") or [""])[0])
        href = (f"evidence-page:{page}:{esc(node_id)}" if node_id
                else f"evidence-page:{page}:")
        return (f"<a href='{href}' "
                f"style='text-decoration:none; color:#1f2937;'>{body}</a>")
    return body


def has_stale_evidence(findings: list[dict],
                       available_run_id: str | None) -> bool:
    """是否存在来自其他解析运行的证据（跨版本定位需降级说明）。"""
    if not available_run_id:
        return False
    for finding in findings:
        for evidence in finding.get("evidence_records") or []:
            run_id = str(evidence.get("parse_run_id") or "")
            if run_id and run_id != available_run_id:
                return True
    return False


def verified_item_html(finding: dict,
                       available_run_id: str | None = None) -> str:
    """一条已抽取内容：字段名一行、值一行、条件/时限分行；不显示状态标签。"""
    payload = _payload(finding)
    label = _label_of(finding)
    value = _value_of(finding) or "—"
    meta = _meta_lines(payload, _value_of(finding))
    body = (f"<p style='margin:10px 0 2px; line-height:1.5'>"
            f"<b>{esc(label)}</b></p>"
            f"<p style='margin:0; line-height:1.7'>{_readable(value, 60)}</p>")
    if meta:
        body += ("<p style='margin:2px 0 6px; color:#555; line-height:1.7'>"
                 "<small>" + "<br>".join(meta) + "</small></p>")
    pages: list[int] = []
    for evidence in finding.get("evidence_records") or []:
        try:
            page = int(evidence.get("page_number", -1)) + 1
        except (TypeError, ValueError):
            continue
        if page > 0 and page not in pages:
            pages.append(page)
    if pages:
        body += ("<p style='margin:0 0 8px; color:#777'>"
                 f"<small>原文：第 {'、'.join(str(p) for p in sorted(pages))} 页</small></p>")
    elif not meta:
        body += "<div style='height:6px'></div>"
    return _first_evidence_link(finding, body, available_run_id)


def _has_payment_numbers(finding: dict) -> bool:
    structured = _payload(finding).get("structured") or {}
    if not isinstance(structured, dict):
        return False
    if str(structured.get("ratio") or "").strip():
        return True
    amount = structured.get("amount")
    return isinstance(amount, dict) and bool(str(amount.get("text") or "").strip())


def _has_display_content(finding: dict) -> bool:
    """确实缺失且没有任何结构化要点的字段省略，不编造占位值。"""
    payload = _payload(finding)
    return bool(_value_of(finding) or _has_payment_numbers(finding)
                or _meta_lines(payload, ""))


def analysis_scope_html(scope: dict | None) -> str:
    """合同分析页的"分析范围"一行：证明整份文档参与了分析。

    数据来自分析任务结果（analyzed_pages / analyzed_nodes / document_page_count）。
    """
    if not isinstance(scope, dict):
        return ""
    pages = [int(p) for p in (scope.get("analyzed_pages") or [])]
    total = scope.get("document_page_count")
    nodes = scope.get("analyzed_nodes")
    if not pages and not nodes:
        return ""
    parts: list[str] = []
    if pages:
        span = f"第 {min(pages) + 1}–{max(pages) + 1} 页"
        if isinstance(total, int) and total > 0 and len(pages) < total:
            parts.append(f"分析范围：{len(pages)}/{total} 页（{span}）")
        elif isinstance(total, int) and total > 0:
            parts.append(f"分析范围：全部 {total} 页（{span}）")
        else:
            parts.append(f"分析范围：{len(pages)} 页（{span}）")
    if isinstance(nodes, int) and nodes > 0:
        parts.append(f"{nodes} 个文本块")
    return "<p><small>" + esc(" · ".join(parts)) + "</small></p>"


def field_findings_html(findings: list[dict]) -> str:
    """字段结论 → HTML（值突出、状态中文、证据按页列出并带「查看原文」）。"""
    parts: list[str] = []
    for finding in findings:
        fname = esc(finding.get("field_name") or "未知字段")
        value = esc(finding.get("value", "-"))
        semantic = SEMANTIC_TEXT.get(finding.get("semantic_status"),
                                     finding.get("semantic_status") or "-")
        parts.append(
            "<div style='margin:8px 0; padding:8px; border:1px solid #e3e3e3;'>"
            f"<span style='font-size:large'><b>{fname}</b> → <b>{value}</b></span>"
            f"<br><small>{esc(semantic)}</small>")
        for ev in finding.get("evidence_records", []):
            try:
                page = int(ev.get("page_number", 0)) + 1
            except (TypeError, ValueError):
                continue
            quote = esc(ev.get("quote", ""))[:100]
            node_id = (ev.get("source_ids") or [""])[0]
            parts.append(
                f"<br><small style='color:#555'>📄 第 {page} 页："
                f"<i>{quote}</i> "
                f"<a href='evidence-page:{page}:{esc(node_id)}'>查看原文</a></small>")
        parts.append("</div>")
    return "".join(parts)


def _compact_meta(payload: dict, limit: int = 4) -> str:
    """把结构化细节压成一行短信息（只保留用户真正关心的几项）。"""
    structured = payload.get("structured") or {}
    parts: list[str] = []
    amount = structured.get("amount")
    if isinstance(amount, dict) and amount.get("text"):
        parts.append(str(amount["text"]))
    for key, label in (("ratio", "比例"), ("condition", "条件"),
                       ("deadline", "时限"), ("exception", "例外"),
                       ("start_date", "起始"), ("end_date", "截止"),
                       ("text", "约定")):
        value = structured.get(key)
        if isinstance(value, str) and value.strip():
            prefix = "" if key == "ratio" else f"{label} "
            parts.append(f"{prefix}{value.strip()}")
        if len(parts) >= limit:
            break
    return " · ".join(parts)


def semantic_item_html(finding: dict) -> str:
    """一条结论压成一行业务内容：名称 → 值 [简短状态] · 关键信息。

    任务包5 整改：整条可点击在中央 PDF 定位（无"查看原文"链接文字、无图标）；
    技术校验说明（依据模糊/无法核验/字段不可识别等）一律不进正文——不能可靠
    确认的项只显示短标签「无法确认」，详细原因由界面汇总进高级详情。
    """
    payload = finding.get("payload") or {}
    status = str(finding.get("semantic_status") or payload.get("status") or "pending")
    # 面向用户的简短状态（技术语义不进正文）
    status_text = {"supported": "已确认", "ambiguous": "无法确认",
                   "unsupported": "无法确认", "conflicting": "存在冲突",
                   "not_found": "未找到", "pending": ""}.get(status, "")
    color = STATUS_COLOR.get(status, "#555555")
    name = payload.get("display_name") or finding.get("field_name") or "未知条目"
    role = payload.get("role_label")
    label = f"{name}（{role}）" if role and role not in str(name) else str(name)
    value = payload.get("value") if payload else finding.get("value")
    value_html = esc(value) if value else "<i>无法确认</i>"
    meta = _compact_meta(payload)
    parts = [
        "<p style='margin:7px 0; line-height:1.7'>"
        f"<b>{esc(label)}</b> → <b>{value_html}</b>",
    ]
    if status_text and status != "supported":
        parts.append(f" <small style='color:{color}'>[{esc(status_text)}]</small>")
    if meta:
        parts.append(f" <small style='color:#555'>· {esc(meta)}</small>")
    parts.append("</p>")
    body = "".join(parts)
    # 整条可点击定位：用第一条证据的页码/节点（无有效证据则不可点击）
    for ev in (finding.get("evidence_records") or [])[:1]:
        try:
            page = int(ev.get("page_number", 0)) + 1
        except (TypeError, ValueError):
            continue
        node_id = (ev.get("source_ids") or [""])[0]
        if node_id:
            return (f"<a href='evidence-page:{page}:{esc(node_id)}' "
                    f"style='text-decoration:none; color:inherit;'>{body}</a>")
        return (f"<a href='evidence-page:{page}:' "
                f"style='text-decoration:none; color:inherit;'>{body}</a>")
    return body


def payment_table_html(findings: list[dict]) -> str:
    """付款安排表：期次 / 比例·金额 / 支付条件 / 依据（四列，避免横向过长）。

    支付条件、时限与例外按独立短句分行（``<br>``），不再拼成一整行。
    """
    rows: list[list[str]] = []
    for finding in findings:
        payload = _payload(finding)
        if payload.get("category") != "payment":
            continue
        structured = payload.get("structured") or {}
        amount = structured.get("amount") if isinstance(
            structured.get("amount"), dict) else {}
        ratio = str(structured.get("ratio") or "").strip()
        money = str((amount or {}).get("text") or "").strip()
        condition_bits = []
        for key, label in (("condition", "条件"), ("deadline", "时限"),
                           ("exception", "例外")):
            value = str(structured.get(key) or "").strip()
            if value:
                condition_bits.append(f"{esc(label)}：{_readable(value, 46)}")
        condition = "<br>".join(condition_bits)
        page = ""
        for ev in finding.get("evidence_records") or []:
            try:
                page_num = int(ev.get("page_number", 0)) + 1
            except (TypeError, ValueError):
                page = ""
                break
            node_id = (ev.get("source_ids") or [""])[0]
            page = (f"<a href='evidence-page:{page_num}:{esc(node_id)}' "
                    f"style='text-decoration:none; color:inherit;'>"
                    f"第 {page_num} 页</a>")
            break
        rows.append([
            esc(payload.get("display_name") or payload.get("key") or ""),
            esc(" / ".join(bit for bit in (ratio, money) if bit)),
            condition or "—",
            page or "—",
        ])
    if not rows:
        return ""
    headers = ["期次", "比例 / 金额", "支付条件", "依据"]
    widths = ["22%", "22%", "46%", "10%"]
    html = ["<table width=\"100%\" border=\"1\" cellspacing=\"0\" "
            "cellpadding=\"4\"><tr>"]
    html.extend(f"<th width=\"{width}\">{esc(h)}</th>"
                for h, width in zip(headers, widths))
    html.append("</tr>")
    for row in rows:
        cells = "".join(f"<td>{cell}</td>" for cell in row)
        html.append("<tr>" + cells + "</tr>")
    html.append("</table>")
    return "".join(html)


def _verbose_analysis_html(findings: list[dict],
                           analysis_run: dict | None = None) -> str:
    """详细模式：保留全部条目与技术统计（仅供测试/导出核对，主界面不用）。"""
    payloads = [f for f in findings if f.get("payload")]
    legacy = [f for f in findings if not f.get("payload")]
    parts: list[str] = []
    if analysis_run:
        mode = MODE_TEXT.get(str(analysis_run.get("mode")), str(analysis_run.get("mode")))
        coverage = analysis_run.get("coverage_json") or analysis_run.get("coverage") or {}
        usage = analysis_run.get("usage_json") or analysis_run.get("usage") or {}
        bits = [f"分析方式：{mode}"]
        if coverage:
            bits.append(
                f"覆盖 {len(coverage.get('pages_with_candidates') or [])}"
                f"/{coverage.get('pages_total')} 页 · "
                f"{coverage.get('nodes_in_candidates')}/{coverage.get('nodes_total')} 个文本块")
        if usage.get("calls"):
            bits.append(f"模型调用 {usage.get('calls')} 次 · "
                        f"{usage.get('total_tokens', 0)} tokens")
        analyzer = analysis_run.get("analyzer")
        if analyzer and analysis_run.get("mode") != "rule_only":
            bits.append(f"模型 {analyzer}")
        parts.append("<p><small>" + esc(" · ".join(bits)) + "</small></p>")
        gaps = coverage.get("gaps") or []
        if gaps:
            parts.append("<p><small style='color:#8a6d1f'>覆盖提示："
                         + esc("；".join(gaps[:3])) + "</small></p>")
        warnings = analysis_run.get("warnings_json") or []
        if warnings:
            parts.append("<p><small style='color:#8a6d1f'>"
                         + esc("；".join(warnings[:3])) + "</small></p>")
        error = analysis_run.get("error")
        if error:
            parts.append("<p><small style='color:#8a1f1f'>"
                         + esc(str(error)[:300]) + "</small></p>")
    # 空值/未找到的条目压缩成一行，避免整页都是"未找到明确值"
    def _is_empty_noise(finding: dict) -> bool:
        payload = finding.get("payload") or {}
        return (str(finding.get("semantic_status")) in ("not_found", "unsupported")
                and not str(payload.get("value") or "").strip())
    noise_labels = [str((finding.get("payload") or {}).get("display_name")
                        or finding.get("field_name") or "")
                    for finding in payloads if _is_empty_noise(finding)]
    payloads = [finding for finding in payloads if not _is_empty_noise(finding)]
    grouped: dict[str, list[dict]] = {}
    for finding in payloads:
        category = (finding.get("payload") or {}).get("category") or "basic"
        grouped.setdefault(category, []).append(finding)
    for category in ("basic", "payment", "clause"):
        items = grouped.get(category)
        if not items:
            continue
        parts.append(f"<h3>{esc(CATEGORY_TEXT.get(category, category))}</h3>")
        if category == "payment":
            table = payment_table_html(items)
            if table:
                parts.append(table)
            continue
        parts.extend(semantic_item_html(item) for item in items)
    if legacy:
        if payloads:
            parts.append("<h3>其他字段</h3>")
        parts.append(field_findings_html(legacy))
    if noise_labels:
        labels = "、".join(label for label in noise_labels[:8] if label)
        more = f" 等 {len(noise_labels)} 项" if len(noise_labels) > 8 else ""
        parts.append(
            "<p><small style='color:#777'>原文中未找到或无法核验："
            f"{esc(labels)}{more}</small></p>")
    return "".join(parts)


def analysis_block_html(findings: list[dict],
                        analysis_run: dict | None = None,
                        *, verbose: bool = False,
                        available_run_id: str | None = None) -> str:
    """按类别展示已抽取内容；主界面不显示状态、覆盖率和校验说明。

    后台/导出保留每条结论真实的 semantic_status、notes 与证据；界面只做
    中性展示，不声称已核验，也不把缺失字段编造成占位值。
    """
    if verbose:
        return _verbose_analysis_html(findings, analysis_run)

    grouped: dict[str, list[dict]] = {}
    for finding in findings:
        if not _has_display_content(finding):
            continue
        category = str(_payload(finding).get("category") or "basic")
        grouped.setdefault(category, []).append(finding)

    parts: list[str] = []
    for category in ("basic", "payment", "clause"):
        items = grouped.get(category)
        if not items:
            continue
        parts.append(f"<h3>{esc(CATEGORY_TEXT.get(category, category))}</h3>")
        if category == "payment":
            table_items = [item for item in items if _has_payment_numbers(item)]
            table = payment_table_html(table_items) if table_items else ""
            if table:
                parts.append(table)
            rest = [item for item in items if item not in table_items]
            parts.extend(verified_item_html(item, available_run_id)
                         for item in rest)
            continue
        parts.extend(verified_item_html(item, available_run_id)
                     for item in items)
    if not parts:
        parts.append("<p>尚未提取到合同信息。点击上方「重新分析」。</p>")
    return "".join(parts)


def _notes_html(notes: list | None) -> str:
    items = [esc(note) for note in (notes or []) if str(note).strip()]
    if not items:
        return ""
    return ("<p><small style='color:#8a6d1f'>提示：" + "；".join(items)
            + "</small></p>")


def _locate_link(page_number: int, node_id: str) -> str:
    """紧凑定位图标（仅用于表格等无法整行包裹的块；段落已整行可点击）。"""
    return (f"<small><a href='locate:{page_number}:{esc(node_id)}' "
            f"title='在左侧 PDF 中定位原文' "
            f"style='text-decoration:none;'>⌖</a></small>")


def _wrap_in_anchor(body_html: str, locate: str, page_number: int,
                    node_id: str) -> str:
    """locate 存在时把整块内容包进定位锚点：整行单击即可在 PDF 定位，
    不添加任何图标/文字按钮/额外行高；否则原样返回。"""
    if locate and node_id:
        page_1based = page_number + 1
        return (f"<a href='locate:{page_1based}:{esc(node_id)}' "
                f"style='text-decoration:none; color:inherit;'>{body_html}</a>")
    return body_html


def build_page_html(page_number: int, status: str,
                    blocks: list[dict] | None, fallback_text: str,
                    nav_pages: list[int] | None = None,
                    doc_summary: str = "",
                    page_notes: list | None = None,
                    text_origin: str | None = None,
                    allow_locate: bool = False) -> str:
    """单页识别结果 → HTML（保留标题/段落/列表/表格结构）。

    任务包5 整改：正文只保留识别内容本身——页码状态/内容块数/引擎/文字来源/
    质量行/页码链接堆等技术信息一律移入解析摘要与高级详情，不再出现在正文。
    - ``page_number`` 为 0 起页索引，展示为 1 起页码（极简页标）；
    - ``blocks`` 为该页结构化块；为空时回退 ``fallback_text`` 并给出空页/失败/
      未识别的面向用户说明；
    - ``allow_locate=True`` 时，带已核实坐标的块**整行可点击**定位 PDF
      （无图标、无文字按钮、无额外行高）；无坐标块不生成任何链接。
    """
    header = f"<h2>第 {page_number + 1} 页</h2>"
    parts = [header]
    if not blocks:
        text = (fallback_text or "").strip()
        if text:
            parts.append(f"<p>{esc(text).replace(chr(10), '<br>')}</p>")
        elif str(status or "") == "ok":
            parts.append("<p><i>（本页无文本内容：该页为空页或在版面中无文本块）</i></p>")
        elif str(status or "") == "failed":
            parts.append("<p><i>（本页识别失败，未产生文字；原因见解析摘要/高级详情）</i></p>")
        elif str(status or "") == "ocr_pending":
            parts.append("<p><i>（本页尚未识别：需要可用的 OCR 引擎）</i></p>")
        else:
            parts.append("<p><i>（本页无文本内容）</i></p>")
        return "<html><body>" + "".join(parts) + "</body></html>"
    for block in blocks:
        btype = block.get("type")
        text = block.get("text") or ""
        bbox = block.get("bbox")
        locate = ""
        if allow_locate and bbox and block.get("node_id"):
            locate = _locate_link(page_number + 1, str(block["node_id"]))
        if btype == "table" and block.get("table"):
            parts.append(_notes_html(block.get("table_notes")))
            node_id = str(block.get("node_id") or "")
            table_id = str((block.get("table") or {}).get("id") or "")
            cell_href_builder = None
            if allow_locate and node_id:
                page_1based = page_number + 1

                def cell_href_builder(cell, _page=page_1based, _node=node_id,
                                      _table=table_id):
                    # 携带 table_id / node_id / row / col：定位到具体单元格，
                    # 没有可信单元格坐标时只做页级降级，不再高亮整表。
                    return (f"locate-cell:{_page}:{esc(_table)}:{esc(_node)}:"
                            f"{int(cell.get('row', 0))}:{int(cell.get('col', 0))}")

            parts.append(table_html(block["table"],
                                    cell_href_builder=cell_href_builder))
        elif btype == "table":
            parts.append(_notes_html(block.get("table_notes")))
            parts.append("<p><small>表格结构无法可靠还原，以下为原文文字：</small></p>")
            parts.append(f"<pre>{esc(text)}</pre>")
        elif btype == "title":
            parts.append(_wrap_in_anchor(f"<h3>{esc(text)}</h3>", locate,
                                         page_number,
                                         str(block.get("node_id") or "")))
        elif btype == "list_item":
            parts.append(_wrap_in_anchor(f"<p>· {esc(text)}</p>", locate,
                                         page_number,
                                         str(block.get("node_id") or "")))
        else:
            parts.append(_wrap_in_anchor(
                f"<p>{esc(text).replace(chr(10), '<br>')}</p>", locate,
                page_number, str(block.get("node_id") or "")))
    return "<html><body>" + "".join(parts) + "</body></html>"
