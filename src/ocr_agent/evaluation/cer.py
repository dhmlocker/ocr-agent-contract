"""OCR 识别质量评估（阶段 2 · T2）。

CER 计算规则在运行任何 OCR 之前固定：
1. 归一化：NFKC 折叠全角/半角（（→(、￥→¥ 等）→ 小写化 → 移除全部空白；
2. CER = 归一化后编辑距离 / 归一化后真值长度（Levenshtein）；
3. 聚合口径：总体 CER = 各页编辑距离之和 / 各页真值长度之和；
4. 真值归一化后为空：识别也为空记 0.0，否则记 1.0（完全错误口径）。

该口径为保守口径：标点全角/半角差异若 NFKC 不能折叠，按错误计。
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass


def normalize_ocr_text(text: str | None) -> str:
    """固定的文本归一化规则（先于 OCR 运行确定，不得事后调整）。"""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.lower()
    return "".join(normalized.split())


def levenshtein_distance(a: str, b: str) -> int:
    """两行/两页文本的编辑距离（插入、删除、替换均记 1）。"""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            substitute = previous[j - 1] + (char_a != char_b)
            insert = previous[j] + 1
            delete = current[j - 1] + 1
            current.append(min(substitute, insert, delete))
        previous = current
    return previous[-1]


@dataclass
class CERResult:
    cer: float
    ref_chars: int
    distance: int


def compute_cer(reference: str | None, hypothesis: str | None) -> CERResult:
    ref = normalize_ocr_text(reference)
    hyp = normalize_ocr_text(hypothesis)
    if not ref:
        return CERResult(cer=0.0 if not hyp else 1.0, ref_chars=0,
                         distance=len(hyp))
    distance = levenshtein_distance(hyp, ref)
    return CERResult(cer=distance / len(ref), ref_chars=len(ref), distance=distance)


def aggregate_cer(items: list[tuple[str | None, str | None]]) -> CERResult:
    """聚合 CER：总编辑距离 / 总真值字符数（跳过真值为空的条目）。"""
    total_distance = 0
    total_ref = 0
    skipped = 0
    for reference, hypothesis in items:
        result = compute_cer(reference, hypothesis)
        if result.ref_chars == 0:
            skipped += 1
            continue
        total_distance += result.distance
        total_ref += result.ref_chars
    if total_ref == 0:
        return CERResult(cer=0.0, ref_chars=0, distance=0)
    result = CERResult(cer=total_distance / total_ref,
                       ref_chars=total_ref, distance=total_distance)
    return result
