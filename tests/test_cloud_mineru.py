"""MinerU 云端接入测试（模拟传输，零网络、零真实密钥）。"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import httpx
import pytest

from conftest import NATIVE_PDF, data_env, wait_task_status  # noqa: F401
from ocr_agent import config, db
from ocr_agent.parsing import ParsingError, load_ir, parse_pdf
from ocr_agent.parsing.cloud import (
    PROVIDER_MINERU,
    MineruClient,
    MineruError,
    content_list_to_pages,
)
from ocr_agent.parsing.cloud import mineru_ocr as mineru_mod

# 模拟 MinerU content_list：三列表格 + 标题 + 普通文本（对齐 image_sample 第 1 页版式）
CONTENT_LIST = [
    {"type": "text", "text": "设备维护服务合同", "text_level": 1, "page_idx": 0},
    {"type": "text", "text": "甲方：测试甲公司", "page_idx": 0},
    {"type": "table",
     "table_body": ("<table><tr><td>项目</td><td>金额</td><td>备注</td></tr>"
                    "<tr><td>维护费</td><td>￥30,000.00</td><td>含税</td></tr>"
                    "<tr><td>耗材费</td><td>￥20,000.00</td><td>实报实销</td></tr></table>"),
     "page_idx": 0},
    {"type": "text", "text": "第 2 页正文。", "page_idx": 1},
]


def _seed(src_pdf: Path) -> str:
    import hashlib

    import pymupdf

    data = src_pdf.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    rel = f"documents/{sha}.pdf"
    target = config.data_dir() / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        page_count = pdf.page_count
    doc_id = "doc-minerutest"
    with db.session(config.db_path()) as conn:
        db.insert_document(conn, doc_id=doc_id, sha256=sha,
                           original_name=src_pdf.name, storage_rel_path=rel,
                           page_count=page_count, size_bytes=len(data))
    return doc_id


def _zip_bytes(content_list: list) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("full.md", "# 设备维护服务合同\n甲方：测试甲公司")
        zf.writestr("doc_content_list.json",
                    json.dumps(content_list, ensure_ascii=False))
    return buf.getvalue()


class TransportRecorder:
    """按 MinerU 四步流程模拟 HTTP；记录调用次数。"""

    def __init__(self, poll_states: list[str] | None = None) -> None:
        self.poll_states = poll_states or ["done"]
        self.submit_calls = 0
        self.upload_calls = 0
        self.poll_calls = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/file-urls/batch"):
            self.submit_calls += 1
            return httpx.Response(200, json={"code": 0, "data": {
                "batch_id": "batch-1",
                "file_urls": ["https://oss.example/upload"]}})
        if "oss.example" in url:
            self.upload_calls += 1
            return httpx.Response(200)
        if "/extract-results/batch/" in url:
            self.poll_calls += 1
            state = (self.poll_states[self.poll_calls - 1]
                     if self.poll_calls <= len(self.poll_states)
                     else self.poll_states[-1])
            item: dict = {"state": state}
            if state == "done":
                item["full_zip_url"] = "https://cdn.example/result.zip"
            return httpx.Response(200, json={"code": 0,
                                             "data": {"extract_result": [item]}})
        return httpx.Response(404, text="not found")


def _client(recorder: TransportRecorder, **kw) -> MineruClient:
    defaults = dict(token="test-token", poll_interval_s=0.01, max_wait_s=1.0)
    defaults.update(kw)
    return MineruClient(
        client=httpx.Client(transport=httpx.MockTransport(recorder.handler)),
        **defaults)


def test_content_list_to_pages_table_and_titles():
    pages = content_list_to_pages(CONTENT_LIST, [0, 1])
    assert set(pages) == {"0", "1"}
    blocks0 = pages["0"]
    assert blocks0[0]["type"] == "title"
    table_block = next(b for b in blocks0 if b["type"] == "table")
    assert table_block["table"]["rows"] == 3
    assert table_block["table"]["columns"] == 3, "三列表格应还原为 3 列"
    assert any(c["text"] == "￥30,000.00" for c in table_block["table"]["cells"])
    assert len(table_block["table"]["cells"]) == 9
    assert any(b["type"] == "paragraph" and "第 2 页正文" in b["text"]
               for b in pages["1"])


def test_mineru_full_flow_and_ir(data_env, monkeypatch):
    recorder = TransportRecorder()
    client = _client(recorder)
    monkeypatch.setattr(mineru_mod, "_download_bytes",
                        lambda url, timeout_s=300.0: _zip_bytes(CONTENT_LIST))
    doc_id = _seed(NATIVE_PDF)
    run = parse_pdf(doc_id, engine="mineru",
                    consent_callback=lambda r: True, cloud_client=client)

    assert run.status == "completed"
    assert run.engine == "mineru-cloud"
    assert recorder.submit_calls == 1 and recorder.upload_calls == 1

    ir = load_ir(run.id)
    assert any(n.type == "title" and n.text == "设备维护服务合同" for n in ir.nodes)
    assert len(ir.tables) == 1
    table = ir.tables[0]
    assert (table.rows, table.columns) == (3, 3), "三列表格不得合并/丢列"
    assert any(c.text == "维护费" for c in table.cells)
    assert all(c.source_ids[0] in {s.id for s in ir.sources} for c in table.cells)
    assert all(s.precision == "page_only" for s in ir.sources), \
        "MinerU content_list 未提供归一化坐标，来源应保持 page_only"

    # 原始解析产物：batch_id、content_list、zip 均保存
    raw_dir = Path(run.raw_artifact).parent
    ocr_raw = json.loads((raw_dir / "ocr_raw.json").read_text(encoding="utf-8"))
    assert ocr_raw["batch_id"] == "batch-1"
    assert any(item["type"] == "table" for item in ocr_raw["content_list"])
    assert Path(ocr_raw["zip_path"]).is_file()


def test_zip_unsafe_paths_rejected(data_env, tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("full.md", "x")
        zf.writestr("../evil.txt", "pwned")
    zip_path = tmp_path / "result.zip"
    zip_path.write_bytes(buf.getvalue())

    with pytest.raises(MineruError) as exc:
        mineru_mod._safe_extract(zip_path, tmp_path / "out")
    assert "ZIP_UNSAFE" in str(exc.value)
    assert not (tmp_path / "evil.txt").exists(), "路径穿越成员不得写出"


def test_timeout_then_resume_no_resubmit(data_env, monkeypatch):
    """轮询超时 → 失败但 batch_id 入状态文件；再次解析按 ID 查询，不重新提交。"""
    recorder = TransportRecorder(poll_states=["running"])
    client = _client(recorder, max_wait_s=0.15)
    doc_id = _seed(NATIVE_PDF)

    run1 = parse_pdf(doc_id, engine="mineru",
                     consent_callback=lambda r: True, cloud_client=client)
    assert run1.status == "failed"
    assert "CLOUD_POLL_TIMEOUT" in (run1.error or "")
    assert "batch-1" in (run1.error or "")

    # 恢复：同一 recorder 第二次解析，poll 返回 done + 下载被 mock
    recorder.poll_states = ["done"]
    monkeypatch.setattr(mineru_mod, "_download_bytes",
                        lambda url, timeout_s=300.0: _zip_bytes(CONTENT_LIST))
    run2 = parse_pdf(doc_id, engine="mineru",
                     consent_callback=lambda r: True, cloud_client=client)
    assert run2.status == "completed"
    assert recorder.submit_calls == 1, "恢复查询不得重新提交收费任务"
    assert recorder.poll_calls >= 3


def test_cancel_during_poll(data_env):
    recorder = TransportRecorder(poll_states=["running", "running"])
    client = _client(recorder, max_wait_s=5.0, cancel_check=lambda: True)
    doc_id = _seed(NATIVE_PDF)
    with pytest.raises(ParsingError) as exc:
        parse_pdf(doc_id, engine="mineru",
                  consent_callback=lambda r: True, cloud_client=client)
    assert exc.value.code == "CANCELLED"
    assert recorder.submit_calls == 1  # 已提交的任务中止轮询，不重发


def test_consent_denied_zero_calls(data_env):
    recorder = TransportRecorder()
    client = _client(recorder)
    doc_id = _seed(NATIVE_PDF)
    with pytest.raises(ParsingError) as exc:
        parse_pdf(doc_id, engine="mineru", consent_callback=lambda r: False,
                  cloud_client=client)
    assert exc.value.code == "CLOUD_CONSENT_DENIED"
    assert recorder.submit_calls == 0, "拒绝授权时不得产生任何上传"


def test_mock_response_hook(data_env, monkeypatch, tmp_path):
    mock_file = tmp_path / "mineru_mock.json"
    mock_file.write_text(json.dumps({"content_list": CONTENT_LIST}),
                         encoding="utf-8")
    monkeypatch.setenv("OCR_AGENT_MINERU_MOCK_RESPONSE", str(mock_file))
    monkeypatch.setenv("OCR_AGENT_MINERU_API_TOKEN", "test-token-fake")

    client = MineruClient()  # 无 transport：钩子生效时不触网
    doc_id = _seed(NATIVE_PDF)
    run = parse_pdf(doc_id, engine="mineru",
                    consent_callback=lambda r: True, cloud_client=client)
    assert run.status == "completed"
    assert run.engine == "mineru-cloud"


def _upload(api, path: Path) -> httpx.Response:
    return api.post("/documents",
                    files={"file": (path.name, path.read_bytes(),
                                    "application/pdf")})


def test_worker_parse_mineru_e2e(cluster, api, tmp_path, monkeypatch):
    """Worker 全流程（模拟响应）：MinerU 解析任务完成且 IR 落盘。"""
    mock_file = tmp_path / "mineru_mock.json"
    mock_file.write_text(json.dumps({"content_list": CONTENT_LIST}),
                         encoding="utf-8")
    monkeypatch.setenv("OCR_AGENT_MINERU_MOCK_RESPONSE", str(mock_file))
    worker2 = cluster.start_worker(env_extra={
        "OCR_AGENT_MINERU_MOCK_RESPONSE": str(mock_file),
        "OCR_AGENT_OCR_ENGINE": "none"})
    try:
        cluster.wait_worker_ready(api, timeout_s=15)
        doc = _upload(api, NATIVE_PDF).json()
        consent = {"granted": True, "provider": PROVIDER_MINERU,
                   "pages_count": doc["page_count"],
                   "granted_at": "2026-11-08T00:00:00+00:00"}
        r = api.post("/tasks", json={
            "type": "parse", "document_ids": [doc["document_id"]],
            "idempotency_key": "pm-1",
            "params": {"engine": "mineru", "consent": consent}})
        assert r.status_code == 201
        task, _ = wait_task_status(api, r.json()["task_id"],
                                   {"completed"}, timeout_s=45)
        result = task["result"]
        assert result["type"] == "parse"
        assert result["parse_status"] == "completed"
        assert "mineru-cloud" in result["engine"]
        assert result["pages"]["0"]["text"], "应包含识别文字预览"
    finally:
        cluster.stop_worker(worker2)
