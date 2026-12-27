"""合同 PDF 只读盘点脚本（阶段 0）。

对指定目录/文件做只读统计，输出 JSON 摘要（stdout）：
匿名编号、文件大小、SHA-256（前16位）、页数、是否加密、
逐页类型初判（文字层/纯图像/稀疏文字/空）、语言初判、可用性异常。

约束：不输出、不保存任何合同正文内容；不修改原文件；
对无法读取的文件如实记录异常并继续。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

import pymupdf

MIN_TEXT_PAGE_CHARS = 50  # 判定为"有文字层页面"的最小字符数

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def sha256_prefix(path: Path, n: int = 16) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:n]


def language_guess(text: str) -> str:
    total = sum(1 for ch in text if not ch.isspace())
    if total == 0:
        return "待测（无文字层）"
    cjk = sum(1 for ch in text if _CJK_RE.match(ch))
    latin = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    cjk_ratio, latin_ratio = cjk / total, latin / total
    if cjk_ratio >= 0.15 and latin_ratio >= 0.15:
        return "中英混合"
    if cjk_ratio >= 0.15:
        return "中文"
    if latin_ratio >= 0.30:
        return "英文"
    return "其他/符号为主"


def classify_page(page: pymupdf.Page) -> tuple[str, int, int]:
    try:
        text = page.get_text("text") or ""
    except Exception:
        return "读取失败", 0, 0
    n_text = len(text.strip())
    try:
        n_images = len(page.get_images(full=False))
    except Exception:
        n_images = 0
    if n_text >= MIN_TEXT_PAGE_CHARS:
        return "文字层", n_text, n_images
    if n_images > 0 and n_text == 0:
        return "纯图像", n_text, n_images
    if n_images > 0:
        return "图像+少量文字", n_text, n_images
    if n_text > 0:
        return "稀疏文字", n_text, n_images
    return "空页", n_text, n_images


def doc_type_summary(page_kinds: list[str]) -> str:
    kinds = set(page_kinds)
    text_pages = sum(1 for k in page_kinds if k == "文字层")
    if kinds == {"文字层"}:
        return "原生文字"
    if kinds <= {"纯图像"}:
        return "扫描（无可提取文字层）"
    if text_pages and (kinds & {"纯图像", "图像+少量文字", "稀疏文字", "空页"}):
        return "混合"
    if kinds == {"空页"}:
        return "待测（全部页面无内容）"
    return "待测"


def inventory_file(path: Path, sample_id: str) -> dict[str, object]:
    record: dict[str, object] = {
        "id": sample_id,
        "file_size_bytes": path.stat().st_size,
        "sha256_16": sha256_prefix(path),
        "usable": True,
        "notes": [],
    }
    try:
        doc = pymupdf.open(str(path))
    except Exception as exc:  # 损坏或非 PDF
        record.update({"usable": False, "error": f"无法打开: {type(exc).__name__}"})
        return record

    try:
        encrypted = doc.needs_pass or doc.is_encrypted
        record["encrypted"] = bool(encrypted)
        if encrypted:
            record["usable"] = False
            record["notes"].append("加密 PDF，未解密、未做内容检查")
            doc.close()
            return record

        page_kinds: list[str] = []
        for page in doc:
            kind, _n_text, _n_img = classify_page(page)
            page_kinds.append(kind)
        record["page_count"] = doc.page_count
        record["page_kinds"] = page_kinds
        record["doc_type"] = doc_type_summary(page_kinds)

        # 语言初判：仅统计字符类别占比，不输出文本内容
        sample_text = ""
        for page in doc:
            if len(sample_text) > 4000:
                break
            t = page.get_text("text") or ""
            if t.strip():
                sample_text += t
        record["language_guess"] = language_guess(sample_text)
    except Exception as exc:
        record["usable"] = False
        record["notes"].append(f"读取异常: {type(exc).__name__}")
    finally:
        try:
            doc.close()
        except Exception:
            pass
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description="合同 PDF 只读盘点（不输出正文）")
    parser.add_argument("targets", nargs="+", type=Path, help="PDF 文件或目录")
    args = parser.parse_args()

    pdf_files: list[Path] = []
    for target in args.targets:
        if target.is_dir():
            pdf_files.extend(sorted(p for p in target.iterdir() if p.suffix.lower() == ".pdf"))
        elif target.suffix.lower() == ".pdf":
            pdf_files.append(target)
        else:
            print(f"跳过非 PDF 目标: {target.name}", file=sys.stderr)
    if not pdf_files:
        print("未找到任何 PDF 文件", file=sys.stderr)
        return 2

    results = [
        inventory_file(path, f"C-{index:02d}")
        for index, path in enumerate(sorted(pdf_files), start=1)
    ]
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
