"""评估子包：OCR 识别质量指标（阶段 2 · T2）。CER 规则先于 OCR 运行固定。"""

from ocr_agent.evaluation.cer import (
    CERResult,
    aggregate_cer,
    compute_cer,
    levenshtein_distance,
    normalize_ocr_text,
)

__all__ = [
    "CERResult",
    "aggregate_cer",
    "compute_cer",
    "levenshtein_distance",
    "normalize_ocr_text",
]
