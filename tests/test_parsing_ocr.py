"""阶段 2 · T2 集成测试：OCR 接入 parse_pdf（真实子进程识别，非 mock）。

- paddle 用例复用 week2 `.venv-paddle` 环境与已下载模型（缺环境则 skip，
  见 T2 资源核查报告的部署说明）；
- CER 按固定规则对真值计算，门槛 ≤10%；
- 引擎不可用时扫描页保持 ocr_pending，不产生虚构文本。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import SCANNED_PDF
from ocr_agent import config, db
from ocr_agent.evaluation.cer import aggregate_cer
from ocr_agent.parsing import load_ir, parse_pdf
from ocr_agent.parsing.ocr_engine import DEFAULT_PADDLE_PYTHON, DEFAULT_TESSERACT


def _seed(src_pdf: Path, tmp_path: Path) -> str:
    import hashlib

    data = src_pdf.read_bytes()
    sha256 = hashlib.sha256(data).hexdigest()
    rel_path = f"documents/{sha256}.pdf"
    target = config.data_dir() / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    import pymupdf

    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        page_count = pdf.page_count
    doc_id = "doc-ocrtest01"
    with db.session(config.db_path()) as conn:
        db.insert_document(
            conn, doc_id=doc_id, sha256=sha256, original_name=src_pdf.name,
            storage_rel_path=rel_path, page_count=page_count, size_bytes=len(data),
        )
    return doc_id


def _make_mixed_pdf(tmp_path: Path, native_src: Path) -> Path:
    import pymupdf

    out_path = tmp_path / "mixed_ocr.pdf"
    src = pymupdf.open(str(native_src))
    doc = pymupdf.open()
    doc.insert_pdf(src, from_page=0, to_page=0)
    page = doc.new_page(width=595, height=842)
    pix = src[0].get_pixmap(dpi=150)
    page.insert_image(page.rect, pixmap=pix)
    doc.save(str(out_path))
    doc.close()
    src.close()
    return out_path


def _sources_by_id(ir):
    return {s.id: s for s in ir.sources}


def test_paddle_ocr_scanned_cer_gate(data_env, monkeypatch):
    if not DEFAULT_PADDLE_PYTHON.is_file():
        pytest.skip("week2 PaddleOCR 环境不存在（复用部署见 T2 资源核查报告）")
    monkeypatch.setenv("OCR_AGENT_OCR_ENGINE", "paddle")

    scanned = SCANNED_PDF.parent / "synthetic_contract_003_scanned.pdf"
    truth = json.loads(
        (SCANNED_PDF.parent / "synthetic_contract_003_ground_truth.json")
        .read_text(encoding="utf-8"))
    doc_id = _seed(scanned, data_env)
    run = parse_pdf(doc_id)

    assert run.status == "completed", run.error
    assert "+ocr:paddleocr" in run.engine
    assert run.failed_pages == []

    ir = load_ir(run.id)
    assert ir.nodes, "OCR 应产生真实文字节点"
    sources_by_id = _sources_by_id(ir)
    assert len(ir.nodes) == len(ir.sources)
    for node in ir.nodes:
        source = sources_by_id[node.source_ids[0]]
        assert source.page == 0
        assert source.quote == node.text
        assert source.bbox is not None and source.precision == "block"
        assert all(0.0 <= v <= 1.0 for v in source.bbox)

    # CER 验收门槛（固定规则）：IR 中 OCR 文本对真值 ≤ 10%
    page_items = []
    for truth_page in truth["pages"]:
        page_text = "\n".join(
            node.text for node in ir.nodes
            if sources_by_id[node.source_ids[0]].page == truth_page["index"])
        page_items.append((truth_page["full_text"], page_text))
    aggregate = aggregate_cer(page_items)
    assert aggregate.cer <= 0.10, f"OCR CER 超出门槛: {aggregate.cer:.4f}"

    # 真实 OCR 原始产物保留
    assert Path(run.raw_artifact).parent.joinpath("ocr_raw.json").is_file()


def test_tesseract_mixed_pipeline(data_env, monkeypatch, tmp_path):
    if not DEFAULT_TESSERACT.is_file():
        pytest.skip("系统 Tesseract 不存在")
    monkeypatch.setenv("OCR_AGENT_OCR_ENGINE", "tesseract")

    doc_id = _seed(_make_mixed_pdf(tmp_path, SCANNED_PDF.parent
                                   / "synthetic_contract_native.pdf"), tmp_path)
    run = parse_pdf(doc_id)
    assert run.status == "completed", run.error
    assert "+ocr:tesseract" in run.engine

    ir = load_ir(run.id)
    assert [p.status for p in ir.pages] == ["ok", "ok"]
    page0_sources = [s for s in ir.sources if s.page == 0]
    page1_sources = [s for s in ir.sources if s.page == 1]
    assert page0_sources and page1_sources, "原生页与 OCR 页均应有来源"
    sources_by_id = _sources_by_id(ir)
    page1_text = "\n".join(
        node.text for node in ir.nodes
        if sources_by_id[node.source_ids[0]].page == 1)
    # OCR 页识别出真实文字（非虚构）：与真值高度重合
    truth = json.loads(
        (SCANNED_PDF.parent / "synthetic_contract_ground_truth.json")
        .read_text(encoding="utf-8"))
    cer = aggregate_cer([(truth["pages"][0]["full_text"], page1_text)]).cer
    assert cer <= 0.10, f"Tesseract 对清晰扫描页 CER 超门槛: {cer:.4f}"


def test_ocr_engine_unavailable_graceful(data_env, monkeypatch):
    monkeypatch.setenv("OCR_AGENT_OCR_ENGINE", "paddle")
    monkeypatch.setenv("OCR_AGENT_PADDLE_PYTHON",
                       str(data_env / "missing" / "python.exe"))
    doc_id = _seed(SCANNED_PDF, data_env)
    run = parse_pdf(doc_id)

    assert run.status == "partial", "引擎不可用时不得标 completed"
    assert run.ir_artifact is not None
    ir = load_ir(run.id)
    assert all(p.status == "ocr_pending" for p in ir.pages)
    assert ir.nodes == [], "OCR 不可用时不得产生虚构文本"
    assert run.error and "不可用" in run.error
