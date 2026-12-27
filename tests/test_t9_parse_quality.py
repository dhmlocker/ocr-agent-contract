"""任务包整改 · PDF 原生文字解析质量门测试。

覆盖四类 PDF（对应整改指令第三部分）：
1. 原生文字型：直接提取（不调 OCR）；
2. 扫描图片型：进入 OCR 路径，OCR 不可用时如实 ocr_pending（不标成功）；
3. 混合型：按页分别处理（原生页提取、扫描页待 OCR）——回归
   tests/test_t2_parsing.py 的既有断言；
4. 有文字层但质量很差的 PDF：有效字符占比过低 → 转入 OCR 路径
   （不把乱码/符号堆当"解析成功"）。
"""

from __future__ import annotations

import json
import hashlib
from pathlib import Path

import pymupdf

from ocr_agent import config, db
from ocr_agent.parsing import parse_pdf
from ocr_agent.parsing.extract import classify_page
from ocr_agent.parsing.runner import load_ir
from ocr_agent.search.fts import search_clauses
from conftest import NATIVE_PDF, SCANNED_PDF, FIXTURES


def _import_pdf_bytes(data: bytes, doc_id: str, name: str) -> None:
    sha = hashlib.sha256(data).hexdigest()
    rel = f"documents/{sha}.pdf"
    target = config.data_dir() / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        page_count = pdf.page_count
    with db.session(config.db_path()) as conn:
        db.insert_document(conn, doc_id=doc_id, sha256=sha,
                           original_name=name, storage_rel_path=rel,
                           page_count=page_count, size_bytes=len(data))


def _make_low_quality_pdf(path) -> None:
    """构造"有文字层但质量很差"的 PDF：800 字符中有效字符（中文/字母/数字）
    占比极低，绝大多数为缺字形符号（真实错误编码场景的典型表现）。"""
    doc = pymupdf.open()
    page = doc.new_page()
    for i, y in enumerate(range(72, 660, 30)):
        page.insert_text((72, y), "·····························"
                         + "###$$$%%" + f"{i:03d}", fontsize=11)
    doc.save(str(path))
    doc.close()


def test_classify_low_quality_text_layer_goes_to_ocr():
    """分类级：文字层有效字符占比过低 → scan（转 OCR），不冒充原生成功。"""
    doc = pymupdf.open()
    page = doc.new_page()
    for i, y in enumerate(range(72, 660, 30)):
        page.insert_text((72, y), "·····························"
                         + "###$$$%%" + f"{i:03d}", fontsize=11)
    result = classify_page(page)
    doc.close()
    assert result.kind == "scan", f"低质量文字层应转 OCR（{result.reason}）"
    assert "质量不足" in result.reason
    assert str(result.text_chars) in result.reason


def test_classify_normal_native_page_unaffected():
    """回归：正常中文/英文页面不因质量门误判（有效字符占比高）。"""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "本合同总价款为人民币壹拾万元整，双方应当"
                     "诚实守信、勤勉尽责，按照约定全面履行各自的义务。" * 8,
                     fontname="china-s", fontsize=11)
    result = classify_page(page)
    doc.close()
    assert result.kind == "native", "正常中文页不得被质量门误判"
    assert "质量不足" not in result.reason

    doc2 = pymupdf.open()
    page2 = doc2.new_page()
    page2.insert_text((72, 72),
                      "The total contract price is RMB 100,000 and the "
                      "purchaser shall pay within ten working days. " * 6,
                      fontsize=11)
    result2 = classify_page(page2)
    doc2.close()
    assert result2.kind == "native", "英文页面不得被质量门误判"


def test_classify_scan_pages_unchanged():
    """回归：扫描页分类行为不变。"""
    doc = pymupdf.open(str(SCANNED_PDF))
    result = classify_page(doc[0])
    doc.close()
    assert result.kind == "scan"


def test_parse_low_quality_pdf_enters_ocr_path(data_env):
    """解析级：低质量文字层页进入 OCR 路径——OCR 不可用时如实 ocr_pending，
    raw 记录质量原因；不把乱码页标记为解析成功。"""
    lowq = config.data_dir() / "lowq.pdf"
    _make_low_quality_pdf(lowq)
    _import_pdf_bytes(lowq.read_bytes(), "doc-lowq", "低质量文字层.pdf")
    run = parse_pdf("doc-lowq", engine="local")

    assert run.status == "partial", "OCR 不可用时不得标记 completed"
    assert set(run.page_statuses.values()) == {"ocr_pending"}
    ir = load_ir(run.id)
    assert ir.pages[0].status == "ocr_pending"
    assert ir.pages[0].text_origin == "native", "文字层来源仍如实记录"

    raw = json.loads(Path(run.raw_artifact).read_text(encoding="utf-8"))
    scan_pages = [p for p in raw.get("pages", []) if p.get("kind") == "scan"]
    assert scan_pages, "低质量页应按扫描页进入 OCR 路径"
    assert "质量不足" in (scan_pages[0].get("reason") or ""), \
        "raw 应记录质量门触发原因"


def test_parse_native_pdf_skips_ocr(data_env):
    """解析级：原生文字页直接提取（不进 OCR）。"""
    _import_pdf_bytes(NATIVE_PDF.read_bytes(), "doc-native", "native.pdf")
    run = parse_pdf("doc-native", engine="local")
    assert run.status == "completed"
    assert set(run.page_statuses.values()) == {"ok"}
    ir = load_ir(run.id)
    assert all(p.text_origin == "native" for p in ir.pages)
    assert any(s.quote.strip() for s in ir.sources), "原生页应有文字节点"


def test_parse_mixed_pdf_per_page_routing(data_env):
    """解析级：混合型按页分别处理（原生提取 / 扫描页待 OCR）。"""
    mixed = FIXTURES / "t2_mixed_native_scan.pdf"
    _import_pdf_bytes(mixed.read_bytes(), "doc-mixed-t9", "mixed.pdf")
    run = parse_pdf("doc-mixed-t9", engine="local")
    assert run.status == "partial"
    ir = load_ir(run.id)
    statuses = [page.status for page in ir.pages]
    assert statuses == ["ok", "ocr_pending", "ok"], \
        "混合型必须按页分别处理（原生提取 / 扫描页待 OCR）"


def test_low_quality_parse_search_honest(data_env):
    """低质量页无文本 → 无 FTS 索引、无检索结果（如实，不虚构）。"""
    lowq = config.data_dir() / "lowq2.pdf"
    _make_low_quality_pdf(lowq)
    _import_pdf_bytes(lowq.read_bytes(), "doc-lowq2", "低质量文字层2.pdf")
    run = parse_pdf("doc-lowq2", engine="local")
    assert run.status == "partial"
    with db.session(config.db_path()) as conn:
        hits = search_clauses(conn, "doc-lowq2", "任何关键词")
    assert hits == [], "ocr_pending 页无文本，不得产生检索结果"
