"""合同分析子包：规则字段抽取 + 任务包3 语义抽取（规则 + 大模型）与证据校验。"""

from ocr_agent.analysis.engine import (
    AnalyzeOptions,
    analyze_from_ir,
    analyze_nodes,
    merge_items,
    rule_items_from_nodes,
)
from ocr_agent.analysis.extract import extract_fields
from ocr_agent.analysis.qa import answer_question
from ocr_agent.analysis.schema import (
    AnalysisResult,
    CoverageReport,
    EvidenceRef,
    LlmUsage,
    SemanticItem,
)
from ocr_agent.analysis.store import (
    add_review,
    export_json,
    export_markdown,
    get_analysis_run,
    get_findings,
    save_analysis_result,
    save_field_findings,
    save_qa_finding,
)

__all__ = [
    "AnalysisResult",
    "AnalyzeOptions",
    "CoverageReport",
    "EvidenceRef",
    "LlmUsage",
    "SemanticItem",
    "add_review",
    "analyze_from_ir",
    "analyze_nodes",
    "answer_question",
    "export_json",
    "export_markdown",
    "extract_fields",
    "get_analysis_run",
    "get_findings",
    "merge_items",
    "rule_items_from_nodes",
    "save_analysis_result",
    "save_field_findings",
    "save_qa_finding",
]
