"""离线重放测试：用已保存的真实 DeepSeek-OCR 响应验证解析与展示（零网络）。

夹具 deepseek_real_response_sample.json 为一次真实云端调用的原始响应
（内容为公开文件的识别文本）。重放验证：
- 清理后无任何 <|...|> 标记残留；
- 第 1 页中文表格被结构化（rows/columns/rowspan 正确）；
- 第 2 页英文段落完整（末句保留、归一化后与理想清理文本一致）；
- 重新加载（load_ir）与展示一致。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from conftest import NATIVE_PDF, data_env  # noqa: F401 - data_env 为 pytest 夹具
from ocr_agent.evaluation.cer import normalize_ocr_text
from ocr_agent.parsing import load_ir, parse_pdf
from ocr_agent.parsing.cloud import clean_cloud_text
from ocr_agent.parsing.cloud.deepseek_ocr import parse_html_table

REAL_RESPONSE = (Path(__file__).resolve().parents[1] / "tests" / "fixtures"
                 / "deepseek_real_response_sample.json")


class ReplayClient:
    """按保存的原始响应重放（零网络）。"""

    api_base = "https://api.siliconflow.cn/v1"

    def __init__(self, payload: dict) -> None:
        self._by_index = {p["page_index"]: p for p in payload["pages"]}
        self.model_id = payload.get("model", "deepseek-ai/DeepSeek-OCR")
        self.calls = 0

    def endpoint(self) -> str:
        return "https://api.siliconflow.cn/v1/chat/completions"

    def send_page(self, image_path, page_index,
                  cancel_check=None):
        self.calls += 1
        page = self._by_index[page_index]
        from ocr_agent.parsing.cloud.deepseek_ocr import CloudOcrPageResult

        return CloudOcrPageResult(page_index=page_index, status="ok",
                                  content=page["content"])


@pytest.fixture()
def real_payload() -> dict:
    return json.loads(REAL_RESPONSE.read_text(encoding="utf-8"))


def test_offline_replay_of_real_response(data_env, real_payload):
    doc_id = _seed(NATIVE_PDF)  # 2 页文档，与响应页数一致
    run = parse_pdf(doc_id, engine="deepseek",
                    consent_callback=lambda r: True,
                    cloud_client=ReplayClient(real_payload))

    assert run.status == "completed"
    assert run.failed_pages == []
    ir = load_ir(run.id)
    sources = {s.id: s for s in ir.sources}

    # 1) 无任何标记残留
    for node in ir.nodes:
        assert "<|" not in node.text, f"节点含标记残留: {node.text[:60]!r}"
        assert "sub_title" not in node.text and "/det" not in node.text

    # 2) 第 1 页中文表格结构化（含 rowspan）
    assert len(ir.tables) == 1, "HTML 表格应被可靠结构化"
    table = ir.tables[0]
    assert table.rows == 7 and table.columns == 2
    assert any(c.text == "特专科技行业" for c in table.cells)
    d_cell = next(c for c in table.cells if c.text.startswith("(d)"))
    assert d_cell.row_span == 2
    assert all(c.source_ids and c.source_ids[0] in sources for c in table.cells)

    # 3) 第 2 页英文段落完整（末句保留）
    page1_text = "\n".join(n.text for n in ir.nodes
                           if sources[n.source_ids[0]].page == 1)
    assert "which provides discounts on our products." in page1_text

    # 4) 无文本遗漏：逐块对比——非表格块归一化文本依序一致；
    #    表格块：单元格文字（结构化）与原始 HTML 去标签文字一致
    from ocr_agent.parsing.cloud import cloud_blocks

    for page in real_payload["pages"]:
        blocks = cloud_blocks(page["content"])
        actual_nodes = [n for n in ir.nodes
                        if sources[n.source_ids[0]].page == page["page_index"]]
        if any(b["type"] == "table" for b in blocks):
            non_table_blocks = [b for b in blocks if b["type"] != "table"]
            actual_non_table = [normalize_ocr_text(n.text) for n in actual_nodes
                                if n.type != "table"]
            expected_non_table = [normalize_ocr_text(
                re.sub(r"(?m)^#+\s*", "", b["text"])) for b in non_table_blocks]
            assert actual_non_table == expected_non_table, \
                f"页 {page['page_index']} 非表格文本存在差异（遗漏/重复）"
            assert len(ir.tables) == sum(1 for b in blocks if b["type"] == "table")
            table_html = next(b["table_html"] for b in blocks
                              if b["type"] == "table")
            html_text = normalize_ocr_text(re.sub(r"<[^>]+>", "", table_html))
            cells_text = normalize_ocr_text(
                "".join(c.text for t in ir.tables for c in t.cells))
            assert cells_text == html_text, "表格单元格文字与原始表格文字不一致"
        else:
            actual_texts = [normalize_ocr_text(n.text) for n in actual_nodes]
            expected_texts = [normalize_ocr_text(
                re.sub(r"(?m)^#+\s*", "", b["text"])) for b in blocks]
            assert actual_texts == expected_texts, \
                f"页 {page['page_index']} 重放存在文本差异（遗漏/重复）"

    # 5) 重新加载一致
    reloaded = load_ir(run.id)
    assert reloaded.model_dump() == ir.model_dump()


def test_html_table_parser_rowspan_and_br():
    html = ("<table><tr><td>行业</td><td>领域</td></tr>"
            "<tr><td rowspan=\"2\">(d) 新能源<br/>及节能环保</td><td>新储能</td></tr>"
            "<tr><td>新农业</td></tr></table>")
    parsed = parse_html_table(html)
    assert parsed is not None
    assert parsed["rows"] == 3 and parsed["columns"] == 2
    d_cell = next(c for c in parsed["cells"] if c["text"].startswith("(d)"))
    assert d_cell["row_span"] == 2
    assert "\n" in d_cell["text"]  # <br> 转为换行
    assert any(c["text"] == "新农业" for c in parsed["cells"])


def test_parse_html_table_rejects_broken():
    assert parse_html_table("<table><tr><td>只有一行</td></tr></table>") is not None
    assert parse_html_table("not a table") is None


def _seed(src: Path) -> str:
    import hashlib

    from ocr_agent import config, db

    data = src.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    rel = f"documents/{sha}.pdf"
    target = config.data_dir() / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    import pymupdf

    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        page_count = pdf.page_count
    doc_id = "doc-replay001"
    with db.session(config.db_path()) as conn:
        db.insert_document(conn, doc_id=doc_id, sha256=sha,
                           original_name=src.name, storage_rel_path=rel,
                           page_count=page_count, size_bytes=len(data))
    return doc_id
