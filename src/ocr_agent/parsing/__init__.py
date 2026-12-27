"""解析子包：原生 PDF 解析、ParseRun 与 DocumentIR 1.0（阶段 2 · T1）。

OCR 引擎接入（T2）与检索（T3）在后续任务中实现。
"""

from ocr_agent.parsing.extract import classify_page, extract_native_page
from ocr_agent.parsing.models import (
    DocumentIR,
    IRNode,
    IRPage,
    IRSource,
    IRTable,
    ParseRun,
    validate_ir_dict,
)
from ocr_agent.parsing.runner import ParsingError, load_ir, parse_pdf

__all__ = [
    "DocumentIR",
    "IRNode",
    "IRPage",
    "IRSource",
    "IRTable",
    "ParseRun",
    "ParsingError",
    "classify_page",
    "extract_native_page",
    "load_ir",
    "parse_pdf",
    "validate_ir_dict",
]
