"""合同问答引擎（阶段 3）：FTS5 检索 + 规则答案构建。

不调用大模型。基于 FTS5 检索匹配节点，从节点文本中提取直接答案。
无法确定时如实返回 "无法从合同文本中确定"。
"""

from __future__ import annotations

import re

from ocr_agent.search.fts import search_clauses


def _extract_question_keywords(question: str) -> list[str]:
    """从问题中提取检索关键词（去除疑问词和虚词）。"""
    stop_words = {
        "什么", "哪些", "如何", "怎样", "多少", "为什么", "是否", "能否",
        "请问", "告诉我", "我想知道", "合同", "本合同", "的", "是", "在",
        "了", "有", "和", "与", "该", "此", "哪些",
    }
    # 按标点和空格分词
    segments = re.split(r'[？?，,。.\s、；;！!]+', question)
    keywords = []
    for seg in segments:
        seg = seg.strip()
        if not seg or seg in stop_words:
            continue
        keywords.append(seg)
    # 如果过滤后没有关键词，用整个问题（去掉问号）
    if not keywords:
        cleaned = re.sub(r'[？?？?]+$', '', question).strip()
        if cleaned:
            keywords.append(cleaned)
    # 问答模式词表补充：问题分段整串（如“尾款何时支付”）作为 FTS 短语
    # 往往无法命中原文，而领域词（如“尾款”）才是高精度检索词
    for qa in _QA_PATTERNS:
        for kw in qa["keywords"]:
            if kw in question and kw not in keywords:
                keywords.append(kw)
    return keywords


# 问答模式：问题关键词 → 答案提取规则
_QA_PATTERNS: list[dict] = [
    {
        "keywords": ["甲方", "委托方", "出租方", "甲方是谁"],
        "answer_field": "party_a",
        "answer_pattern": re.compile(r"甲方[（(][^）)]*[）)][：:]\s*(.+)"),
    },
    {
        "keywords": ["乙方", "受托方", "承租方", "乙方是谁"],
        "answer_field": "party_b",
        "answer_pattern": re.compile(r"乙方[（(][^）)]*[）)][：:]\s*(.+)"),
    },
    {
        "keywords": ["总价款", "总金额", "费用总额", "月租金", "金额"],
        "answer_field": "total_amount",
        "answer_pattern": re.compile(
            r"(?:总价款|费用总额|月租金)(?:为|是)[：:]?\s*(人民币[^。,\n]+)"),
    },
    {
        "keywords": ["尾款", "尾款何时", "尾款什么时候"],
        "answer_field": "final_payment",
        "answer_pattern": re.compile(r"尾款[：:]?(.{10,80})[。.]"),
    },
    {
        "keywords": ["预付款", "预付款何时"],
        "answer_field": "prepayment",
        "answer_pattern": re.compile(r"预付款[：:](.{10,80})[。.]"),
    },
    {
        "keywords": ["签署日期", "签订日期", "签署", "什么时候签"],
        "answer_field": "sign_date",
        "answer_pattern": re.compile(r"(?:签署日期|签订日期)[：:]\s*(\d{4}年\d{1,2}月\d{1,2}日)"),
    },
    {
        "keywords": ["押金", "保证金"],
        "answer_field": "deposit",
        "answer_pattern": re.compile(r"押金(?:为|是)\s*(.+?)[，,。]"),
    },
    {
        "keywords": ["租金", "月租金", "租金多少"],
        "answer_field": "monthly_rent",
        "answer_pattern": re.compile(r"月租金(?:为|是)\s*(人民币[^，,。]+)"),
    },
    {
        "keywords": ["履行期限", "服务期限", "租赁期限", "期限"],
        "answer_field": "performance_period",
        "answer_pattern": re.compile(r"(?:履行期限|服务期限|租赁期限)[：:]\s*(.+)"),
    },
    {
        "keywords": ["逾期", "违约金", "违约"],
        "answer_field": "penalty",
        "answer_pattern": re.compile(r"(每逾期一日[^\n。]+)"),
    },
    {
        "keywords": ["付款条件", "付款需要", "支付条件"],
        "answer_field": "payment_condition",
        "answer_pattern": re.compile(r"(验收合格[^\n。]*)"),
    },
]


def answer_question(document_id: str, question: str,
                    conn, parse_run_id: str | None = None) -> dict:
    """基于 FTS5 检索 + 规则模式回答合同问题。

    返回 {"answer", "status", "evidence": [{"quote","page_number","node_id"}]}。
    无法确定时 status = "not_found"。
    """
    keywords = _extract_question_keywords(question)
    if not keywords:
        return {"answer": "无法解析问题关键词。", "status": "not_found", "evidence": []}

    # 用多个关键词组合搜索
    all_evidence = []
    best_answer = ""
    best_status = "not_found"

    for kw in keywords:
        hits = search_clauses(conn, document_id, kw, parse_run_id=parse_run_id)
        for hit in hits:
            all_evidence.append({
                "quote": hit["quote"],
                "page_number": hit["page_number"],
                "node_id": hit["node_id"],
            })

    if not all_evidence:
        return {"answer": "在合同文本中未找到与该问题相关的内容。",
                "status": "not_found", "evidence": []}

    # 去重（同一 node_id 只保留一条）
    seen_ids = set()
    unique_evidence = []
    for ev in all_evidence:
        if ev["node_id"] not in seen_ids:
            seen_ids.add(ev["node_id"])
            unique_evidence.append(ev)

    # 尝试用 QA 模式提取直接答案
    node_texts = [ev["quote"] for ev in unique_evidence]
    for qa in _QA_PATTERNS:
        matched_keywords = [kw for kw in qa["keywords"] if kw in question]
        if not matched_keywords:
            continue
        for text in node_texts:
            match = qa["answer_pattern"].search(text)
            if match:
                best_answer = match.group(1).strip() if match.groups() else match.group(0).strip()
                best_status = "supported"
                break
        if best_status == "supported":
            break

    if best_status != "supported":
        # 回退：返回最相关的匹配文本片段
        if unique_evidence:
            best_answer = unique_evidence[0]["quote"][:200]
            best_status = "ambiguous"
        else:
            best_answer = "无法从合同文本中确定。"
            best_status = "not_found"

    # 证据数量限制（最多 5 条）
    return {
        "answer": best_answer,
        "status": best_status,
        "evidence": unique_evidence[:5],
        "keywords_used": keywords,
    }
