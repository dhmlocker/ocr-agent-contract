"""任务包2 · T2-02/T2-03/T2-04：解析链路、坐标与表格的集成测试（零网络）。

全部使用模拟 MinerU 结果包（content_list + layout.json）与离线 DeepSeek 响应，
不产生任何云端请求；用到的 PDF 均为 tests/fixtures 下的合成样本。
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import httpx
import pymupdf
import pytest

from conftest import NATIVE_PDF, data_env  # noqa: F401 - pytest 夹具
from ocr_agent import config, db
from ocr_agent.parsing import load_ir, parse_pdf, validate_ir_dict
from ocr_agent.parsing.cloud import MineruClient
from ocr_agent.parsing.cloud import mineru_ocr as mineru_mod
from ocr_agent.parsing.runner import parse_result_payload

FIXTURES = Path(__file__).resolve().parent / "fixtures"
TABLE_SCAN_PDF = FIXTURES / "t2_table_scan.pdf"
ROTATED_PDF = FIXTURES / "t2_rotated_native.pdf"
MIXED_PDF = FIXTURES / "t2_mixed_native_scan.pdf"
DEEPSEEK_REAL = FIXTURES / "deepseek_real_response_sample.json"

PAGE_W, PAGE_H = 595.0, 842.0


def _seed(src: Path, doc_id: str = "doc-t2test") -> str:
    data = src.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    rel = f"documents/{sha}.pdf"
    target = config.data_dir() / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        page_count = pdf.page_count
    with db.session(config.db_path()) as conn:
        db.insert_document(conn, doc_id=doc_id, sha256=sha,
                           original_name=src.name, storage_rel_path=rel,
                           page_count=page_count, size_bytes=len(data))
    return doc_id


# ---------------------------------------------------------------------------
# 模拟 MinerU：结果包（content_list.json + layout.json）


class _Recorder:
    def __init__(self) -> None:
        self.submit_calls = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/file-urls/batch"):
            self.submit_calls += 1
            return httpx.Response(200, json={"code": 0, "data": {
                "batch_id": "batch-t2", "file_urls": ["https://oss.example/up"]}})
        if "oss.example" in url:
            return httpx.Response(200)
        if "/extract-results/batch/" in url:
            return httpx.Response(200, json={"code": 0, "data": {"extract_result": [
                {"state": "done", "full_zip_url": "https://cdn.example/r.zip"}]}})
        return httpx.Response(404, text="not found")


def _client() -> MineruClient:
    recorder = _Recorder()
    return MineruClient(client=httpx.Client(transport=httpx.MockTransport(
        recorder.handler)), token="t2-token", poll_interval_s=0.01, max_wait_s=2.0)


def _zip_bytes(content_list: list, layout: dict | None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("full.md", "# 合成样本")
        zf.writestr("doc_content_list.json", json.dumps(content_list, ensure_ascii=False))
        if layout is not None:
            zf.writestr("layout.json", json.dumps(layout, ensure_ascii=False))
    return buf.getvalue()


def _layout_page(page_idx: int, size=(PAGE_W, PAGE_H), *,
                 boxes: list[list[float]] | None = None,
                 merge_prev: bool = False) -> dict:
    block_boxes = list(boxes or [])
    if merge_prev and not block_boxes:
        block_boxes = [[0.0, 0.0, 1.0, 1.0]]  # 占位块：只为挂 merge_prev 标记
    blocks = [{"bbox": box, "type": "text", "merge_prev": merge_prev}
              for box in block_boxes]
    return {"page_idx": page_idx, "page_size": [size[0], size[1]],
            "preproc_blocks": blocks, "para_blocks": blocks}


def _run_mineru(monkeypatch, src: Path, content_list: list, layout: dict | None,
                doc_id: str = "doc-t2test"):
    monkeypatch.setattr(mineru_mod, "_download_bytes",
                        lambda url, timeout_s=300.0: _zip_bytes(content_list, layout))
    doc_id = _seed(src, doc_id=doc_id)
    return parse_pdf(doc_id, engine="mineru",
                     consent_callback=lambda request: True,
                     cloud_client=_client())


# ---------------------------------------------------------------------------
# T2-03 坐标


def test_mineru_coords_verified_and_written_to_ir(data_env, monkeypatch):
    """content_list bbox 为 0–1000 网格、layout 为页面单位 → 换算成 0–1 坐标。"""
    content_list = [
        {"type": "text", "text": "合成表格样本说明文字。", "page_idx": 0,
         "bbox": [100, 100, 900, 300]},
        {"type": "text", "text": "第二段说明文字，用于坐标核实。", "page_idx": 0,
         "bbox": [100, 320, 940, 500]},
    ]
    layout = {"pdf_info": [_layout_page(0, boxes=[
        [100 / 1000 * PAGE_W, 100 / 1000 * PAGE_H, 900 / 1000 * PAGE_W, 300 / 1000 * PAGE_H],
        [100 / 1000 * PAGE_W, 320 / 1000 * PAGE_H, 940 / 1000 * PAGE_W, 500 / 1000 * PAGE_H],
    ])]}
    run = _run_mineru(monkeypatch, TABLE_SCAN_PDF, content_list, layout)

    assert run.status == "completed"
    ir = load_ir(run.id)
    assert ir.sources, "应生成来源"
    for source in ir.sources:
        assert source.precision == "block", "已核实坐标应写入 IR（block）"
        assert source.bbox is not None
        assert all(0.0 <= value <= 1.0 for value in source.bbox)
    first = ir.sources[0].bbox
    assert first is not None
    assert first[0] == pytest.approx(0.1, abs=0.01)
    assert first[2] == pytest.approx(0.9, abs=0.01)

    raw = json.loads(Path(run.raw_artifact).read_text(encoding="utf-8"))
    check = raw["coordinate_check"]["mineru"]
    assert check["status"] == "verified"
    assert check["space"] == "normalized_1000"
    assert check["layout_matched"] >= 1


def test_mineru_rotation_aspect_mismatch_keeps_page_only(data_env, monkeypatch):
    """旋转页与引擎页面尺寸长宽比不一致 → 坐标不可信，必须保持 page_only。"""
    content_list = [
        {"type": "text", "text": "第一页正常文字。", "page_idx": 0,
         "bbox": [100, 100, 900, 300]},
        {"type": "text", "text": "第二页旋转页文字。", "page_idx": 1,
         "bbox": [100, 100, 900, 300]},
    ]
    layout = {"pdf_info": [_layout_page(0), _layout_page(1)]}
    run = _run_mineru(monkeypatch, ROTATED_PDF, content_list, layout)
    ir = load_ir(run.id)
    assert all(source.precision == "page_only" for source in ir.sources)
    assert all(source.bbox is None for source in ir.sources)
    raw = json.loads(Path(run.raw_artifact).read_text(encoding="utf-8"))
    assert raw["coordinate_check"]["mineru"]["status"] == "unverified"
    assert "长宽比" in raw["coordinate_check"]["mineru"]["reason"]


def test_mineru_without_layout_keeps_page_only(data_env, monkeypatch, tmp_path):
    mock_file = tmp_path / "mineru_mock.json"
    mock_file.write_text(json.dumps({"content_list": [
        {"type": "text", "text": "没有 layout 的文字块。", "page_idx": 0,
         "bbox": [100, 100, 500, 300]}]}), encoding="utf-8")
    monkeypatch.setenv("OCR_AGENT_MINERU_MOCK_RESPONSE", str(mock_file))
    monkeypatch.setenv("OCR_AGENT_MINERU_API_TOKEN", "fake-token")
    doc_id = _seed(TABLE_SCAN_PDF, doc_id="doc-t2nolayout")
    run = parse_pdf(doc_id, engine="mineru",
                    consent_callback=lambda request: True,
                    cloud_client=MineruClient())
    ir = load_ir(run.id)
    assert ir.sources and all(source.precision == "page_only" for source in ir.sources)
    raw = json.loads(Path(run.raw_artifact).read_text(encoding="utf-8"))
    assert raw["coordinate_check"]["mineru"]["status"] == "unverified"


# ---------------------------------------------------------------------------
# T2-02 空页 / 缺失页 / 部分成功


def test_mineru_empty_page_is_ok_with_note(data_env, monkeypatch):
    content_list = [{"type": "text", "text": "第二页正文。", "page_idx": 1,
                     "bbox": [100, 100, 900, 300]}]
    layout = {"pdf_info": [_layout_page(0, boxes=[]), _layout_page(1)]}
    run = _run_mineru(monkeypatch, ROTATED_PDF, content_list, layout)

    assert run.status == "completed", "空页是成功解析，不应拉低为失败"
    ir = load_ir(run.id)
    page0 = next(page for page in ir.pages if page.index == 0)
    assert page0.status == "ok"
    assert any("无文本块" in note for note in page0.notes)


def test_mineru_page_missing_from_layout_is_failed(data_env, monkeypatch):
    content_list = [{"type": "text", "text": "第一页正文。", "page_idx": 0,
                     "bbox": [100, 100, 900, 300]}]
    layout = {"pdf_info": [_layout_page(0)]}  # 缺第 2 页
    run = _run_mineru(monkeypatch, ROTATED_PDF, content_list, layout)

    assert run.status == "partial"
    assert 1 in run.failed_pages
    ir = load_ir(run.id)
    page1 = next(page for page in ir.pages if page.index == 1)
    assert page1.status == "failed"
    assert any("未包含该页" in note or "无可用内容" in note for note in page1.notes)


def test_mixed_pdf_pages_distinguished_without_ocr(data_env):
    """混合 PDF：原生页直接取字、扫描页如实保持 ocr_pending（不伪造文字）。"""
    doc_id = _seed(MIXED_PDF, doc_id="doc-mixed")
    run = parse_pdf(doc_id, engine="local")
    assert run.status == "partial"
    ir = load_ir(run.id)
    assert [page.status for page in ir.pages] == ["ok", "ocr_pending", "ok"]
    assert [page.text_origin for page in ir.pages] == ["native", "native", "native"]
    # 扫描页没有任何节点（不虚构），原生页有文字
    sources_page = {}
    for source in ir.sources:
        sources_page.setdefault(source.page, 0)
        sources_page[source.page] += 1
    assert sources_page.get(1, 0) == 0
    assert sources_page.get(0, 0) > 0

    payload = parse_result_payload(run.id)
    page1 = payload["pages"]["1"]
    assert page1["status"] == "ocr_pending"
    assert page1["empty"] is True
    assert payload["pages"]["0"]["empty"] is False
    assert payload["quality"]["coordinate"]["status"] == "unverified"


# ---------------------------------------------------------------------------
# T2-03 跨页多来源


def test_cross_page_continuation_merges_into_multi_source_node(data_env, monkeypatch):
    content_list = [
        {"type": "text", "text": "乙方应按以下方式", "page_idx": 0,
         "bbox": [100, 700, 900, 760]},
        {"type": "text", "text": "支付合同价款。", "page_idx": 1,
         "bbox": [100, 100, 900, 160]},
    ]
    layout = {"pdf_info": [_layout_page(0), _layout_page(1, merge_prev=True)]}
    run = _run_mineru(monkeypatch, ROTATED_PDF, content_list, layout)

    ir = load_ir(run.id)
    multi = [node for node in ir.nodes if len(node.source_ids) > 1]
    assert len(multi) == 1, "上游显式标记且上段未结束，应合并为一个节点"
    node = multi[0]
    assert "乙方应按以下方式" in node.text and "支付合同价款。" in node.text
    pages = sorted({source.page for source in ir.sources if source.id in node.source_ids})
    assert pages == [0, 1], "跨页节点必须保留两页来源"
    assert validate_ir_dict(ir.model_dump()) == []


def test_cross_page_not_merged_when_paragraph_ended(data_env, monkeypatch):
    content_list = [
        {"type": "text", "text": "第一条 本合同自签订之日起生效。", "page_idx": 0,
         "bbox": [100, 700, 900, 760]},
        {"type": "text", "text": "第二条 付款方式如下。", "page_idx": 1,
         "bbox": [100, 100, 900, 160]},
    ]
    layout = {"pdf_info": [_layout_page(0), _layout_page(1, merge_prev=True)]}
    run = _run_mineru(monkeypatch, ROTATED_PDF, content_list, layout)
    ir = load_ir(run.id)
    assert all(len(node.source_ids) == 1 for node in ir.nodes), \
        "上段已以句号结束，不得合并"
    assert len(ir.nodes) == 2


# ---------------------------------------------------------------------------
# T2-04 表格


def test_ragged_table_keeps_text_and_marks_partial(data_env, monkeypatch):
    table_body = ("<table><tr><td>项目</td><td>金额</td></tr>"
                  "<tr><td rowspan=\"3\">维护费</td><td>30000</td>"
                  "<td>含税</td></tr></table>")
    content_list = [{"type": "table", "table_body": table_body, "page_idx": 0,
                     "bbox": [100, 100, 900, 400]}]
    layout = {"pdf_info": [_layout_page(0)]}
    run = _run_mineru(monkeypatch, TABLE_SCAN_PDF, content_list, layout)

    ir = load_ir(run.id)
    assert len(ir.tables) == 1
    table = ir.tables[0]
    assert table.structure == "partial", "行列不一致必须标记结构不完整"
    assert table.notes, "结构不完整必须给出质量提示"
    texts = {cell.text for cell in table.cells}
    assert {"项目", "金额", "维护费", "30000", "含税"} <= texts, "单元格文字不得丢失"
    node = next(node for node in ir.nodes if node.type == "table")
    for value in ("项目", "金额", "维护费", "30000", "含税"):
        assert value in node.text, "节点文本必须保留全部可信文字"


def test_table_empty_cells_reported(data_env, monkeypatch):
    table_body = ("<table><tr><td>项目</td><td></td></tr>"
                  "<tr><td></td><td></td></tr></table>")
    content_list = [{"type": "table", "table_body": table_body, "page_idx": 0,
                     "bbox": [100, 100, 900, 400]}]
    layout = {"pdf_info": [_layout_page(0)]}
    run = _run_mineru(monkeypatch, TABLE_SCAN_PDF, content_list, layout)
    ir = load_ir(run.id)
    table = ir.tables[0]
    assert any("空单元格" in note for note in table.notes)


def test_adapter_does_not_drop_upstream_text(data_env, monkeypatch):
    content_list = [
        {"type": "text", "text": "第一段正文。", "page_idx": 0,
         "bbox": [100, 100, 900, 200]},
        {"type": "aside_text", "text": "第 1 页 共 1 页", "page_idx": 0,
         "bbox": [800, 1200, 950, 1250]},
        {"type": "image", "img_path": "x.jpg", "image_caption": ["图 1 付款流程"],
         "page_idx": 0, "bbox": [100, 300, 900, 600]},
    ]
    layout = {"pdf_info": [_layout_page(0)]}
    run = _run_mineru(monkeypatch, TABLE_SCAN_PDF, content_list, layout)
    ir = load_ir(run.id)
    all_text = "\n".join(node.text for node in ir.nodes)
    assert "第一段正文。" in all_text
    assert "第 1 页 共 1 页" in all_text, "aside_text 不得被静默丢弃"
    assert "图 1 付款流程" in all_text, "图片标题不得被丢弃"

    raw = json.loads(Path(run.raw_artifact).read_text(encoding="utf-8"))
    check = raw["content_check"]
    assert check["missing_blocks"] == 0, "适配器不得丢失上游文本块"
    assert check["pages"]["0"]["upstream_blocks"] >= 3


# ---------------------------------------------------------------------------
# DeepSeek 离线重放：坐标是否可用


def test_location_never_mixes_parse_runs(data_env, monkeypatch):
    """检索命中的坐标只能来自它所属的 ParseRun，不得借用其他运行的坐标。"""
    from ocr_agent.api import _attach_ir_location

    content_list = [{"type": "text", "text": "带坐标的解析结果。", "page_idx": 0,
                     "bbox": [100, 100, 900, 300]}]
    layout = {"pdf_info": [_layout_page(0, boxes=[
        [100 / 1000 * PAGE_W, 100 / 1000 * PAGE_H,
         900 / 1000 * PAGE_W, 300 / 1000 * PAGE_H]])]}
    with_coords = _run_mineru(monkeypatch, TABLE_SCAN_PDF, content_list, layout,
                              doc_id="doc-runiso")

    # 同一文档再跑一次「无 layout」的解析 → 该运行没有可信坐标
    ambiguous = [{"type": "text", "text": "带坐标的解析结果。", "page_idx": 0,
                  "bbox": [100, 100, 500, 300]}]
    monkeypatch.setattr(mineru_mod, "_download_bytes",
                        lambda url, timeout_s=300.0: _zip_bytes(ambiguous, None))
    without = parse_pdf("doc-runiso", engine="mineru",
                        consent_callback=lambda request: True,
                        cloud_client=_client())
    assert without.id != with_coords.id
    assert all(source.precision == "page_only"
               for source in load_ir(without.id).sources)

    ir_with = load_ir(with_coords.id)
    node_id = ir_with.nodes[0].id
    hits = [{"node_id": node_id, "page_number": 0,
             "parse_run_id": without.id, "document_id": "doc-runiso"}]
    _attach_ir_location(hits)
    assert hits[0].get("bbox") is None, "跨运行不得借用坐标"

    hits = [{"node_id": node_id, "page_number": 0,
             "parse_run_id": with_coords.id, "document_id": "doc-runiso"}]
    _attach_ir_location(hits)
    assert hits[0].get("bbox") is not None
    assert hits[0].get("precision") == "block"


class _ReplayClient:
    api_base = "https://api.siliconflow.cn/v1"

    def __init__(self, payload: dict) -> None:
        self._by_index = {page["page_index"]: page for page in payload["pages"]}
        self.model_id = payload.get("model", "deepseek-ai/DeepSeek-OCR")

    def endpoint(self) -> str:
        return "https://api.siliconflow.cn/v1/chat/completions"

    def send_page(self, image_path, page_index,
                  cancel_check=None):
        from ocr_agent.parsing.cloud.deepseek_ocr import CloudOcrPageResult

        page = self._by_index[page_index]
        return CloudOcrPageResult(page_index=page_index, status="ok",
                                  content=page["content"])


def test_deepseek_replay_uses_verified_det_coordinates(data_env):
    """真实响应离线重放：det 经核实后应产生块级坐标（此前一律 page_only）。"""
    payload = json.loads(DEEPSEEK_REAL.read_text(encoding="utf-8"))
    doc_id = _seed(NATIVE_PDF, doc_id="doc-t2ds")
    run = parse_pdf(doc_id, engine="deepseek",
                    consent_callback=lambda request: True,
                    cloud_client=_ReplayClient(payload))

    ir = load_ir(run.id)
    located = [source for source in ir.sources if source.precision == "block"]
    assert located, "已核实的 det 坐标应写入 IR"
    for source in located:
        assert source.bbox is not None
        assert all(0.0 <= value <= 1.0 for value in source.bbox)
    raw = json.loads(Path(run.raw_artifact).read_text(encoding="utf-8"))
    assert raw["coordinate_check"]["deepseek"]["status"] == "verified"
    assert raw["coordinate_check"]["deepseek"]["pages_verified"] >= 1

    result = parse_result_payload(run.id)
    quality = result["quality"]["coordinate"]
    assert quality["status"] == "verified"
    page0_blocks = result["pages"]["0"]["blocks"]
    assert any(block["bbox"] for block in page0_blocks), "界面载荷应带块级坐标"
