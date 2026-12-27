"""PyMuPDF 逐页分类与原生文字提取（阶段 2 · T1）。

分类规则（不把"文字少于 50 字"当作唯一标准）：
- 有效字符数 >= min_native_chars            → 原生页（文字层充足）；
- 0 < 字符数 < 阈值 且 无整页图像            → 原生页（短文本原生页，如封面/标题页）；
- 整页图像（图像面积占页面 >= 阈值比例）      → 扫描页（即使叠加少量文字，
  如"可搜索扫描件"的水印/编号，文字不可作为正文使用，待 OCR 统一处理）；
- 无文字且无图像                             → 扫描页待 OCR（如实标记，不虚构文本）。

提取：按 get_text("dict") 的块（block）切分节点，块坐标归一化到 0–1
（左上原点），精度记为 block；坐标异常时 bbox=None、precision=page_only，
不得伪造精准坐标。
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass

import pymupdf

MIN_NATIVE_CHARS = 50
FULLPAGE_IMAGE_RATIO = 0.8
TITLE_SIZE_FACTOR = 1.25
TITLE_SIZE_MIN = 13.5


@dataclass
class PageClassification:
    index: int
    kind: str            # "native" | "scan"
    text_chars: int
    fullpage_image: bool
    reason: str


@dataclass
class ExtractedNode:
    type: str            # "title" | "paragraph"
    text: str
    page: int
    bbox: tuple[float, float, float, float] | None
    precision: str       # "block" | "page_only"
    table: dict | None = None  # 原生页暂不生成结构化表格（T1 约定）


def _effective_char_stats(text: str) -> tuple[int, int]:
    """统计 (非空白字符总数, 有效字符数)。

    有效字符 = 对阅读有意义的字符：CJK 汉字/假名、拉丁/希腊/西里尔字母、
    数字。标点、符号、替换符（U+FFFD）、私用区、几何符号（如缺字形的"·"）
    不计入——错误编码的文字层往往表现为这类字符占绝大多数。
    """
    total = 0
    effective = 0
    for ch in text:
        if ch.isspace():
            continue
        total += 1
        code = ord(ch)
        if (0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF
                or 0xF900 <= code <= 0xFAFF or 0x3040 <= code <= 0x30FF
                or 0xAC00 <= code <= 0xD7AF
                or 0x0041 <= code <= 0x005A or 0x0061 <= code <= 0x007A
                or 0x00C0 <= code <= 0x024F or 0x0370 <= code <= 0x04FF
                or 0x0030 <= code <= 0x0039):
            effective += 1
    return total, effective


def classify_page(
    page: pymupdf.Page,
    *,
    min_native_chars: int = MIN_NATIVE_CHARS,
    fullpage_ratio: float = FULLPAGE_IMAGE_RATIO,
) -> PageClassification:
    text = page.get_text("text") or ""
    chars = len("".join(text.split()))
    rect = page.rect
    area = abs(float(rect.width) * float(rect.height))
    fullpage = False
    try:
        for item in page.get_images(full=True):
            try:
                for image_rect in page.get_image_rects(item):
                    if area > 0 and abs(image_rect.width * image_rect.height) >= area * fullpage_ratio:
                        fullpage = True
            except Exception:
                continue  # 单个图像定位失败不影响分类
    except Exception:
        pass  # 图像信息不可用时按字符数规则兜底

    if chars >= min_native_chars:
        # 质量门（任务包整改）：有文字层 ≠ 有可用文字——错误编码/缺字形
        # 的文字层提取出来大量是符号与替换符，必须转入 OCR，不能当作
        # 原生页"成功"提取出乱码。
        total, effective = _effective_char_stats(text)
        if effective < max(10, int(chars * 0.25)):
            return PageClassification(
                page.number, "scan", chars, fullpage,
                f"文字层质量不足（有效字符 {effective}/{chars}），转 OCR")
        return PageClassification(page.number, "native", chars, fullpage,
                                  "文字层字符数充足")
    if chars > 0 and not fullpage:
        return PageClassification(page.number, "native", chars, fullpage,
                                  "文字层字符较少但无整页图像，按原生页处理")
    if fullpage:
        reason = ("整页图像叠加少量文字，按扫描页处理" if chars > 0
                  else "整页图像、无文字层")
        return PageClassification(page.number, "scan", chars, fullpage, reason)
    return PageClassification(page.number, "scan", chars, fullpage,
                              "无可提取文字层，待 OCR")


def _normalize_bbox(page: pymupdf.Page,
                    bbox) -> tuple[float, float, float, float] | None:
    """未旋转文字块坐标 → 显示空间 0–1（左上原点）；异常时返回 None。

    ``get_text()`` 返回的是**未旋转**、裁剪框相对坐标；阅读器与 pdfium 渲染
    呈现的是旋转后的显示坐标。旋转页必须先做 ``rotation_matrix`` 变换，
    否则整页坐标会错位（任务包2 · T2-03 实测结论）。
    """
    from ocr_agent.parsing.coords import normalize_rect, pdf_rect_to_display

    if bbox is None:
        return None
    try:
        display = pdf_rect_to_display(page, bbox)
    except (TypeError, ValueError):
        return None
    return normalize_rect(display, float(page.rect.width), float(page.rect.height))


def extract_native_page(page: pymupdf.Page) -> tuple[list[ExtractedNode], dict]:
    """提取原生页文字块 → 节点列表 + 原始块数据（供 raw 产物落盘诊断）。"""
    doc_dict = page.get_text("dict")
    blocks = [b for b in doc_dict.get("blocks", []) if b.get("type") == 0]

    span_sizes = [
        span.get("size", 0.0)
        for block in blocks for line in block.get("lines", [])
        for span in line.get("spans", [])
        if span.get("text", "").strip()
    ]
    body_size = statistics.median(span_sizes) if span_sizes else 0.0

    nodes: list[ExtractedNode] = []
    for block in blocks:
        lines = block.get("lines") or []
        text = "\n".join(
            "".join(span.get("text", "") for span in line.get("spans", []))
            for line in lines
        ).strip()
        if not text:
            continue
        bbox = _normalize_bbox(page, block.get("bbox"))
        max_size = max(
            (span.get("size", 0.0) for line in lines for span in line.get("spans", [])
             if span.get("text", "").strip()),
            default=0.0,
        )
        node_type = ("title"
                     if body_size > 0 and max_size >= max(TITLE_SIZE_MIN, body_size * TITLE_SIZE_FACTOR)
                     else "paragraph")
        nodes.append(ExtractedNode(
            type=node_type,
            text=text,
            page=page.number,
            bbox=bbox,
            precision="block" if bbox is not None else "page_only",
        ))

    return nodes, {"index": page.number, "blocks": doc_dict.get("blocks", [])}
