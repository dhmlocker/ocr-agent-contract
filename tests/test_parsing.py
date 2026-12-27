"""阶段 2 · T1 测试：原生解析、ParseRun、DocumentIR 1.0 与校验器。

全部使用阶段 0 合成样本（tests/fixtures/），不涉及真实合同。
覆盖验收点：原生文字提取、页码/引文/坐标关联、扫描页标记不造假、
混合 PDF 逐页区分、产物重载、重复解析不覆盖历史、非法 IR 被拒绝。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pymupdf
import pytest

from conftest import NATIVE_PDF, SCANNED_PDF, data_env  # noqa: F401 - pytest 夹具
from ocr_agent import config, db
from ocr_agent.parsing import (
    DocumentIR,
    ParsingError,
    load_ir,
    parse_pdf,
    validate_ir_dict,
)


def _seed_document(src_pdf: Path) -> str:
    """模拟导入流程：内容寻址副本 + documents 表记录，返回文档 ID。"""
    data = src_pdf.read_bytes()
    sha256 = hashlib.sha256(data).hexdigest()
    rel_path = f"documents/{sha256}.pdf"
    target = config.data_dir() / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        page_count = pdf.page_count
    doc_id = "doc-test0001"
    with db.session(config.db_path()) as conn:
        db.insert_document(
            conn, doc_id=doc_id, sha256=sha256, original_name=src_pdf.name,
            storage_rel_path=rel_path, page_count=page_count, size_bytes=len(data),
        )
    return doc_id


def _make_mixed_pdf(tmp_path: Path) -> Path:
    """第 1 页 = 原生文字页（复制自合成原生样本），第 2 页 = 整页图像（无文字层）。"""
    out_path = tmp_path / "mixed.pdf"
    src = pymupdf.open(str(NATIVE_PDF))
    doc = pymupdf.open()
    doc.insert_pdf(src, from_page=0, to_page=0)
    page = doc.new_page(width=595, height=842)
    pix = src[0].get_pixmap(dpi=100)
    page.insert_image(page.rect, pixmap=pix)
    doc.save(str(out_path))
    doc.close()
    src.close()
    return out_path


def _make_encrypted_pdf(tmp_path: Path) -> Path:
    out_path = tmp_path / "encrypted.pdf"
    doc = pymupdf.open(str(NATIVE_PDF))
    doc.save(str(out_path), encryption=pymupdf.PDF_ENCRYPT_AES_256,
             owner_pw="owner-secret", user_pw="user-secret")
    doc.close()
    return out_path


def _squash(text: str) -> str:
    return "".join(text.split())


def test_parse_native_pdf_complete(data_env):
    doc_id = _seed_document(NATIVE_PDF)
    run = parse_pdf(doc_id)
    assert run.status == "completed", run.error
    assert run.engine == "pymupdf-text"
    assert run.engine_version and run.engine_version != "unknown"
    assert run.failed_pages == []
    assert run.page_statuses == {"0": "ok", "1": "ok"}

    ir = load_ir(run.id)
    assert isinstance(ir, DocumentIR)
    assert ir.schema_version == "1.0"
    assert ir.parse_run_id == run.id
    assert [p.index for p in ir.pages] == [0, 1]
    assert all(p.status == "ok" for p in ir.pages)
    assert ir.nodes and len(ir.nodes) == len(ir.sources)

    full_text = _squash("\n".join(n.text for n in ir.nodes))
    for phrase in ("验收合格后十个工作日内", "星河科技有限公司", "人民币壹拾万元整"):
        assert phrase in full_text, f"IR 应包含关键文本: {phrase}"

    # 页码关联：尾款条款在第 2 页（页索引 1，0 起）
    tail_nodes = [n for n in ir.nodes if "验收合格后十个工作日内" in n.text]
    assert tail_nodes, "应存在尾款条款节点"
    sources_by_id = {s.id: s for s in ir.sources}
    for node in tail_nodes:
        assert node.type in ("title", "paragraph")
        source = sources_by_id[node.source_ids[0]]
        assert source.page == 1
        assert source.quote == node.text
        assert source.bbox is not None
        assert all(0.0 <= v <= 1.0 for v in source.bbox)
        assert source.precision == "block"

    # 标题识别：16pt 标题应为 title 类型
    assert any(n.type == "title" for n in ir.nodes)
    assert ir.tables == []  # T1 不生成表格（行列可靠时才生成）


def test_parse_scanned_pdf_partial_pending_no_fake_text(data_env):
    doc_id = _seed_document(SCANNED_PDF)
    run = parse_pdf(doc_id)
    assert run.status == "partial", "全部页面待 OCR 时不得标为 completed"
    assert run.failed_pages == []

    ir = load_ir(run.id)
    assert all(p.status == "ocr_pending" for p in ir.pages)
    assert ir.nodes == [], "扫描页不得产生虚构文本"
    assert ir.sources == []

    with db.session(config.db_path()) as conn:
        record = db.get_parse_run(conn, run.id)
    assert record["status"] == "partial"


def test_parse_mixed_pdf(data_env, tmp_path):
    doc_id = _seed_document(_make_mixed_pdf(tmp_path))
    run = parse_pdf(doc_id)
    assert run.status == "partial", "混合 PDF 含待 OCR 页，不得标为 completed"
    assert run.failed_pages == []

    ir = load_ir(run.id)
    assert [p.index for p in ir.pages] == [0, 1]
    assert ir.pages[0].status == "ok"
    assert ir.pages[1].status == "ocr_pending"

    page0_sources = [s for s in ir.sources if s.page == 0]
    page1_sources = [s for s in ir.sources if s.page == 1]
    assert page0_sources, "第 1 页（原生）应有文字节点来源"
    assert not page1_sources, "第 2 页（整页图像）不得产生节点"
    full_text = _squash("\n".join(n.text for n in ir.nodes))
    assert "星河科技有限公司" in full_text


def test_parse_subset_pages(data_env):
    doc_id = _seed_document(NATIVE_PDF)
    run = parse_pdf(doc_id, pages=[0])
    assert run.requested_pages == [0]
    assert run.status == "completed"  # 请求范围内全部成功
    ir = load_ir(run.id)
    assert [p.index for p in ir.pages] == [0]
    with db.session(config.db_path()) as conn:
        record = db.get_parse_run(conn, run.id)
    assert record["requested_pages"] == [0]


def test_rerun_creates_new_run_and_keeps_history(data_env):
    doc_id = _seed_document(NATIVE_PDF)
    run1 = parse_pdf(doc_id)
    ir_path1 = Path(run1.ir_artifact)
    ir_bytes_before = ir_path1.read_bytes()

    run2 = parse_pdf(doc_id)
    assert run2.id != run1.id
    # 历史不覆盖：第一次解析的 IR 文件在第二次解析后保持原样
    assert ir_path1.read_bytes() == ir_bytes_before, "重复解析不得覆盖历史产物"
    # 第二次的 IR 归属第二次运行（parse_run_id 一致），除运行 ID 外内容确定性一致
    ir2 = json.loads(Path(run2.ir_artifact).read_text(encoding="utf-8"))
    ir1 = json.loads(ir_bytes_before.decode("utf-8"))
    assert ir2["parse_run_id"] == run2.id
    assert {k: v for k, v in ir2.items() if k != "parse_run_id"} == \
           {k: v for k, v in ir1.items() if k != "parse_run_id"}, \
        "同一文件两次解析，除 parse_run_id 外 IR 内容应一致"

    with db.session(config.db_path()) as conn:
        runs = db.list_parse_runs(conn, doc_id)
    assert sorted(r["id"] for r in runs) == sorted([run1.id, run2.id])
    assert run1.raw_artifact != run2.raw_artifact
    assert Path(run1.raw_artifact).is_file() and Path(run2.raw_artifact).is_file()


def test_load_ir_errors(data_env):
    doc_id = _seed_document(SCANNED_PDF)
    run = parse_pdf(doc_id)  # 扫描文档：partial 但有 IR 产物（页面标记待 OCR）
    assert load_ir(run.id) is not None

    with pytest.raises(ParsingError) as exc:
        load_ir("pr-nonexistent")
    assert exc.value.code == "PARSE_RUN_NOT_FOUND"


def test_parse_encrypted_pdf_failed(data_env, tmp_path):
    doc_id = _seed_document(_make_encrypted_pdf(tmp_path))
    run = parse_pdf(doc_id)
    assert run.status == "failed"
    assert run.ir_artifact is None
    assert "加密" in (run.error or "")

    with pytest.raises(ParsingError) as exc:
        load_ir(run.id)
    assert exc.value.code == "IR_NOT_AVAILABLE"


def test_parse_error_inputs(data_env):
    doc_id = _seed_document(NATIVE_PDF)
    with pytest.raises(ParsingError) as exc:
        parse_pdf(doc_id, pages=[99])
    assert exc.value.code == "INVALID_PAGES"

    with pytest.raises(ParsingError):
        parse_pdf(doc_id, pages=[])

    with pytest.raises(ParsingError) as exc:
        parse_pdf("doc-missing")
    assert exc.value.code == "DOCUMENT_NOT_FOUND"


def _base_valid_ir() -> dict:
    doc_id = _seed_document(NATIVE_PDF)
    run = parse_pdf(doc_id)
    return json.loads(Path(run.ir_artifact).read_text(encoding="utf-8"))


MUTATIONS = [
    (lambda ir: ir["sources"][0].__setitem__("node_id", "n-9999"), "node_id"),
    (lambda ir: ir["sources"][0].__setitem__("page", 99), "页码"),
    (lambda ir: ir["sources"][0].__setitem__("bbox", (0.1, 0.2, 0.9, 1.5)), "0–1"),
    (lambda ir: ir["sources"][0].__setitem__("bbox", (0.8, 0.2, 0.1, 0.3)), "左上"),
    (lambda ir: ir["sources"][0].__setitem__("bbox", None), "page_only"),
    (lambda ir: ir["sources"][0].__setitem__("precision", "page"), "precision"),
    (lambda ir: ir["sources"][0].__setitem__("quote", ""), "quote"),
    (lambda ir: ir["nodes"][0].__setitem__("type", "h1"), "type 非法"),
    (lambda ir: ir["nodes"][1].__setitem__("order", ir["nodes"][0]["order"]), "order 重复"),
    (lambda ir: ir["nodes"][0].__setitem__("parent_id", "n-missing"), "parent_id"),
    (lambda ir: ir["nodes"][0].__setitem__("source_ids", ["s-9999"]), "悬空来源"),
    (lambda ir: ir["pages"][1].__setitem__("index", 0), "页索引重复"),
    (lambda ir: ir["pages"][0].__setitem__("status", "done"), "status 非法"),
]


@pytest.mark.parametrize("mutate,expected", MUTATIONS)
def test_validate_ir_rejects_illegal(data_env, mutate, expected):
    ir = _base_valid_ir()
    mutate(ir)
    problems = validate_ir_dict(ir)
    assert problems, f"应拒绝非法 IR（预期涉及: {expected}）"
    assert any(expected in p for p in problems), \
        f"问题列表应包含 {expected!r}，实际: {problems[:3]}"


def test_documentir_model_rejects_illegal(data_env):
    ir = _base_valid_ir()
    ir["sources"][0]["node_id"] = "n-9999"
    with pytest.raises(ValueError):
        DocumentIR.model_validate(ir)


def test_documentir_model_accepts_valid(data_env):
    ir = _base_valid_ir()
    model = DocumentIR.model_validate(ir)
    assert model.parse_run_id == ir["parse_run_id"]
