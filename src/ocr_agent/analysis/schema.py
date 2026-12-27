"""任务包3 · T3-01：合同语义结果的统一 Schema（语义层单一事实源）。

设计约束：
- **不改写原文**：``value`` 只能来自原文（或由原文直接计算的形式化字段，
  如金额数字/比例），找不到明确值时为 ``None``；
- **每条确定性结论都要有可核验证据**：``evidence`` 引用具体 ``node_id`` +
  原文引文 + 页码，且必须通过 ``analysis.verify`` 的程序校验；
- **状态诚实地表达不确定性**：
  ``supported``（原文直接支持）/ ``ambiguous``（多义或证据不足）/
  ``conflicting``（不同条款给出冲突值）/ ``not_found``（原文没有）/
  ``unsupported``（模型给了但没有可核验原文）；
- 与既有 Findings/Evidence 表兼容：``to_findings_rows()`` 把语义条目映射成
  既有列（field_name/value/semantic_status/evidence_ids），结构化细节放
  ``payload`` JSON，旧记录（payload 为空）仍可正常读取。
"""

from __future__ import annotations

import re

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Category = Literal["basic", "payment", "clause"]
ItemStatus = Literal["supported", "ambiguous", "conflicting",
                     "not_found", "unsupported", "pending"]
AnalyzerMode = Literal["rule_only", "llm", "llm_partial", "llm_failed"]

STATUS_TEXT = {
    "supported": "原文支持",
    "ambiguous": "依据模糊",
    "conflicting": "存在冲突",
    "not_found": "未找到",
    "unsupported": "缺少可核验原文",
    "pending": "待定",
}

CATEGORY_TEXT = {
    "basic": "基础信息",
    "payment": "付款安排",
    "clause": "条款语义",
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class EvidenceRef(BaseModel):
    """一条可核验的原文证据。"""

    node_id: str
    page_number: int = 0
    quote: str = ""
    precision: str = "page_only"
    verified: bool = False
    problems: list[str] = Field(default_factory=list)


class SemanticItem(BaseModel):
    """一个语义结论（字段、付款笔次或条款义务）。"""

    key: str                                  # 稳定键，如 party:发包人 / payment:1
    category: Category = "basic"
    display_name: str = ""                    # 中文字段名（界面展示）
    role_label: str | None = None             # 原文角色（甲方/发包人/买方…）
    value: str | None = None                  # 原文给出的值（未给出为 None）
    structured: dict = Field(default_factory=dict)  # amount/ratio/deadline/condition…
    status: ItemStatus = "pending"
    source: str = "rule"                      # rule | llm | rule+llm
    notes: list[str] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(default_factory=list)
    refs: list[str] = Field(default_factory=list)   # 相关条款引用（原文"第X条"）

    @field_validator("key")
    @classmethod
    def _key_not_empty(cls, value: str) -> str:
        if not str(value).strip():
            raise ValueError("语义条目的 key 不能为空")
        return value.strip()

    def evidence_dicts(self) -> list[dict]:
        return [ev.model_dump() for ev in self.evidence if ev.verified]

    def payload(self) -> dict:
        data = self.model_dump()
        data["evidence"] = [ev.model_dump() for ev in self.evidence]
        return data


class CoverageReport(BaseModel):
    """覆盖诊断：证明"扫了全文"，同时暴露候选召回不足/预算缺口。"""

    pages_total: int = 0
    pages_with_text: int = 0
    pages_with_candidates: list[int] = Field(default_factory=list)
    nodes_total: int = 0
    nodes_in_candidates: int = 0
    groups_total: int = 0
    groups_analyzed: int = 0
    groups_skipped: list[str] = Field(default_factory=list)
    candidate_chars: int = 0
    sent_chars: int = 0
    gaps: list[str] = Field(default_factory=list)


class LlmUsage(BaseModel):
    calls: int = 0
    retries: int = 0
    prompt_chars: int = 0
    completion_chars: int = 0
    total_tokens: int = 0
    sent_chars: int = 0
    max_calls: int = 0
    max_chars: int = 0
    model: str = ""
    # 每次模型调用累计等待秒数（来自 LlmReply.elapsed_s），用于定位性能瓶颈
    llm_elapsed_s: float = 0.0


class AnalysisResult(BaseModel):
    """一次合同分析任务的全部可追溯结果。"""

    document_id: str
    parse_run_id: str
    analysis_run_id: str = ""
    mode: AnalyzerMode = "rule_only"
    profile: str = "quick"                    # quick / full
    analyzer: str = ""                        # rule-engine / model 名称
    items: list[SemanticItem] = Field(default_factory=list)
    coverage: CoverageReport = Field(default_factory=CoverageReport)
    usage: LlmUsage = Field(default_factory=LlmUsage)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    # 各阶段墙钟耗时（毫秒）：候选召回 / 本地抽取 / 模型 / 合并校验 / 总计
    timings: dict[str, float] = Field(default_factory=dict)
    cancelled: bool = False
    started_at: str = Field(default_factory=now_iso)
    finished_at: str = ""

    def items_by_category(self) -> dict[str, list[SemanticItem]]:
        grouped: dict[str, list[SemanticItem]] = {}
        for item in self.items:
            grouped.setdefault(item.category, []).append(item)
        return grouped

    def payments(self) -> list[dict]:
        """付款安排（按"期次"排序）：只列原文可确认的比例/条件/时限/例外。"""
        items = [item for item in self.items
                 if item.category == "payment"
                 and item.status in ("supported", "ambiguous")]
        def _order(item: SemanticItem) -> tuple[int, str]:
            match = re.search(r"([0-9]+)", item.key)
            return (int(match.group(1)) if match else 999, item.key)
        rows: list[dict] = []
        for index, item in enumerate(sorted(items, key=_order), start=1):
            structured = item.structured or {}
            amount = structured.get("amount") if isinstance(
                structured.get("amount"), dict) else {}
            rows.append({
                "index": index,
                "key": item.key,
                "label": item.display_name or item.key,
                "ratio": structured.get("ratio"),
                "amount": (amount or {}).get("text"),
                "condition": structured.get("condition"),
                "deadline": structured.get("deadline"),
                "exception": structured.get("exception"),
                "status": item.status,
                "page_number": (item.evidence[0].page_number
                                if item.evidence else None),
                "quote": (item.evidence[0].quote[:120] if item.evidence else ""),
            })
        return rows

    def payment_table(self) -> dict | None:
        """付款节点表结构（原文没有付款要素时返回 None，不生成伪表格）。"""
        rows = self.payments()
        if not rows:
            return None
        return {
            "headers": ["期次", "比例", "金额", "触发条件", "时限", "例外",
                        "原文依据"],
            "rows": [[row["label"], row["ratio"] or "", row["amount"] or "",
                      row["condition"] or "", row["deadline"] or "",
                      row["exception"] or "",
                      (f"第 {row['page_number'] + 1} 页"
                       if isinstance(row["page_number"], int) else "")]
                     for row in rows],
            "note": "仅按原文可确认的信息整理；缺失单元格留空，不做推断",
        }

    def counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in self.items:
            counts[item.status] = counts.get(item.status, 0) + 1
        return counts

    def to_findings_rows(self) -> list[dict]:
        """映射为既有 findings 表所需的列（kind=field 保持兼容）。"""
        rows = []
        for item in self.items:
            evidence = item.evidence_dicts()
            rows.append({
                "kind": "field",
                "field_name": item.key,
                "value": item.value,
                "semantic_status": item.status,
                "payload": item.payload(),
                "evidence": evidence,
            })
        return rows


def summarize_for_display(result: AnalysisResult) -> dict:
    """GUI/导出用的轻量摘要（不改变数据本身）。"""
    return {
        "mode": result.mode,
        "analyzer": result.analyzer,
        "counts": result.counts(),
        "coverage": result.coverage.model_dump(),
        "usage": result.usage.model_dump(),
        "warnings": list(result.warnings),
        "errors": list(result.errors),
    }
