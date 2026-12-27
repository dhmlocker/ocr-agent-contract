"""云端 DeepSeek-OCR 接入测试（全部模拟，零网络请求、零真实密钥）。"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from conftest import NATIVE_PDF, data_env  # noqa: F401 - data_env 为 pytest 夹具
from ocr_agent.parsing import ParsingError, load_ir, parse_pdf
from ocr_agent.parsing.cloud import (
    PROVIDER_DEEPSEEK,
    DeepSeekOcrClient,
    clean_cloud_text,
    require_consent,
    validate_task_consent,
)
from ocr_agent.parsing.cloud.deepseek_ocr import CloudOcrPageResult


def _request(**overrides) -> "CloudConsentRequest":
    from ocr_agent.parsing.cloud import CloudConsentRequest

    base = dict(provider=PROVIDER_DEEPSEEK, endpoint="https://fake.example/v1",
                purpose="OCR", file_name="a.pdf", file_sha256="0" * 64,
                pages=(0,), payload_summary="1 页")
    base.update(overrides)
    return CloudConsentRequest(**base)


def test_require_consent_denied_without_callback():
    with pytest.raises(ParsingError) as exc:
        require_consent(None, _request())
    assert exc.value.code == "CLOUD_CONSENT_DENIED"


def test_require_consent_denied_when_refused():
    with pytest.raises(ParsingError) as exc:
        require_consent(lambda request: False, _request())
    assert exc.value.code == "CLOUD_CONSENT_DENIED"


def test_require_consent_passes_when_granted():
    require_consent(lambda request: True, _request())  # 不抛出即通过


def test_validate_task_consent_checks_all_fields():
    ok = {"granted": True, "provider": PROVIDER_DEEPSEEK,
          "pages_count": 2, "granted_at": "2026-11-07T00:00:00+00:00"}
    assert validate_task_consent(ok, provider=PROVIDER_DEEPSEEK, pages_count=2) == []

    bad = dict(ok, granted=False)
    assert any("授权未确认" in p for p in
               validate_task_consent(bad, provider=PROVIDER_DEEPSEEK, pages_count=2))
    assert any("服务商不匹配" in p for p in
               validate_task_consent(ok, provider="其他", pages_count=2))
    assert any("页数" in p for p in
               validate_task_consent(ok, provider=PROVIDER_DEEPSEEK, pages_count=5))
    assert any("授权时间" in p for p in
               validate_task_consent({"granted": True, "provider": PROVIDER_DEEPSEEK,
                                      "pages_count": 2},
                                     provider=PROVIDER_DEEPSEEK, pages_count=2))


def test_clean_cloud_text_strips_markers_keeps_original():
    content = ("<|grounding|># 标题\n<|ref|>甲方：测试甲<|det|>[[1,1,9,9]]\n正文。")
    cleaned, det_blocks = clean_cloud_text(content)
    assert "<|ref|>" not in cleaned and "<|det|>" not in cleaned
    assert "标题" in cleaned and "甲方：测试甲" in cleaned
    assert det_blocks == ["[[1,1,9,9]]"]


def test_clean_cloud_text_handles_closing_tags_and_labels():
    # 真实响应结构：成对 ref（含类别标签）、det 带闭合标记
    content = ("<|ref|>sub_title<|/ref|><|det|>[[31, 8, 108, 28]]<|/det|>\n## 背景资料 \n\n"
               "<|ref|>text<|/ref|><|det|>[[31, 51, 972, 93]]<|/det|>\n2022年10月19日，香港联合交易所。")
    cleaned, det_blocks = clean_cloud_text(content)
    assert "<|" not in cleaned, f"仍有标记残留: {cleaned[:80]!r}"
    assert "sub_title" not in cleaned and "text<|" not in cleaned
    assert "## 背景资料" in cleaned
    assert "2022年10月19日，香港联合交易所。" in cleaned
    assert len(det_blocks) == 2


def test_cloud_blocks_preserves_paragraphs_and_tables():
    from ocr_agent.parsing.cloud import cloud_blocks

    content = ("<|ref|>sub_title<|/ref|><|det|>[[1,1,9,9]]<|/det|>\n## 标题甲 \n\n"
               "正文段落，保留\n内部换行。 \n\n"
               "<|ref|>table<|/ref|><|det|>[[2,2,9,9]]<|/det|>\n"
               "<table><tr><td>行业</td></tr></table>")
    blocks = cloud_blocks(content)
    assert [b["type"] for b in blocks] == ["title", "paragraph", "table"]
    assert blocks[0]["text"] == "标题甲"
    assert "内部换行。" in blocks[1]["text"]
    assert blocks[2]["table_html"].startswith("<table>")


class FakeCloudClient:
    """替代真实客户端的可注入实现（零网络）。"""

    api_base = "https://fake.example"

    def __init__(self, contents: list[str]) -> None:
        self.contents = contents
        self.calls = 0

    def endpoint(self) -> str:  # 与真实客户端一致的方法调用形态
        return "https://fake.example/v1/chat/completions"

    @property
    def model_id(self) -> str:
        return "fake-model"

    def send_page(self, image_path, page_index,
                  cancel_check=None) -> CloudOcrPageResult:
        self.calls += 1
        content = self.contents[min(page_index, len(self.contents) - 1)]
        return CloudOcrPageResult(page_index=page_index, status="ok",
                                  content=content, model="fake-model")


def test_parse_deepseek_without_consent_makes_zero_calls(data_env):
    from test_parsing import _seed_document

    fake = FakeCloudClient(["x"])
    doc_id = _seed_document(NATIVE_PDF)
    with pytest.raises(ParsingError) as exc:
        parse_pdf(doc_id, engine="deepseek", consent_callback=None,
                  cloud_client=fake)
    assert exc.value.code == "CLOUD_CONSENT_DENIED"
    assert fake.calls == 0, "拒绝授权时不得产生任何云端调用"


def test_parse_deepseek_refused_zero_calls(data_env):
    from test_parsing import _seed_document

    fake = FakeCloudClient(["x"])
    doc_id = _seed_document(NATIVE_PDF)
    with pytest.raises(ParsingError) as exc:
        parse_pdf(doc_id, engine="deepseek", consent_callback=lambda r: False,
                  cloud_client=fake)
    assert exc.value.code == "CLOUD_CONSENT_DENIED"
    assert fake.calls == 0


def test_parse_deepseek_builds_ir_page_only(data_env):
    from test_parsing import _seed_document

    fake = FakeCloudClient([
        "<|grounding|># 设备维护服务合同\n<|ref|>甲方：测试甲<|det|>[[1,1,9,9]]\n正文第一行。\n![img](x)",
        "第二页内容。",
    ])
    doc_id = _seed_document(NATIVE_PDF)
    run = parse_pdf(doc_id, engine="deepseek",
                    consent_callback=lambda r: True, cloud_client=fake)

    assert run.status == "completed"
    assert run.engine == "deepseek-ocr-cloud"
    assert fake.calls == 2

    ir = load_ir(run.id)
    assert ir.nodes and len(ir.nodes) == len(ir.sources)
    assert all(s.precision == "page_only" and s.bbox is None for s in ir.sources), \
        "云端 det 坐标语义未验证，必须 page_only，不得伪造位置"
    full_text = "\n".join(n.text for n in ir.nodes)
    assert "<|ref|>" not in full_text and "[[1,1,9,9]]" not in full_text
    assert "设备维护服务合同" in full_text
    assert "正文第一行。" in full_text
    assert "![img](x)" not in full_text, "markdown 图片占位不入正文"

    # 原始产物保留模型原文（含标记），可追溯
    raw = json.loads(Path(run.raw_artifact).parent.joinpath("ocr_raw.json")
                     .read_text(encoding="utf-8"))
    assert "<|grounding|>" in raw["pages"][0]["content"]


def test_client_mock_response_hook(data_env, monkeypatch, tmp_path):
    mock_file = tmp_path / "mock.json"
    mock_file.write_text(json.dumps({"content": "模拟识别结果",
                                     "model": "deepseek-ai/DeepSeek-OCR"}),
                         encoding="utf-8")
    monkeypatch.setenv("OCR_AGENT_DEEPSEEK_MOCK_RESPONSE", str(mock_file))
    monkeypatch.setenv("OCR_AGENT_DEEPSEEK_API_KEY", "test-key-fake")

    client = DeepSeekOcrClient()
    result = client.send_page(str(NATIVE_PDF), 0)
    assert result.status == "ok"
    assert result.content == "模拟识别结果"


def test_client_auth_error_via_mock_transport(data_env, monkeypatch):
    monkeypatch.setenv("OCR_AGENT_DEEPSEEK_API_KEY", "test-key-fake")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer test-key-fake"
        assert b"deepseek-ai/DeepSeek-OCR" in request.read()
        return httpx.Response(401, json={"error": "invalid key"})

    client = DeepSeekOcrClient(
        client=httpx.Client(transport=httpx.MockTransport(handler)))
    result = client.send_page(str(NATIVE_PDF), 0)
    assert result.status == "failed"
    assert "CLOUD_AUTH" in result.error


def test_client_success_via_mock_transport(data_env, monkeypatch):
    monkeypatch.setenv("OCR_AGENT_DEEPSEEK_API_KEY", "test-key-fake")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "id": "req-1", "choices": [{"message": {"content": "<|grounding|>识别文本"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })

    client = DeepSeekOcrClient(
        client=httpx.Client(transport=httpx.MockTransport(handler)))
    result = client.send_page(str(NATIVE_PDF), 0)
    assert result.status == "ok"
    assert result.content == "<|grounding|>识别文本"
    assert result.usage["total_tokens"] == 15


def test_client_key_missing(data_env, monkeypatch):
    for name in ("OCR_AGENT_DEEPSEEK_API_KEY", "SILICONFLOW_API_KEY",
                 "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("ocr_agent.parsing.cloud.deepseek_ocr._cred_read",
                        lambda target: None)

    client = DeepSeekOcrClient()
    result = client.send_page(str(NATIVE_PDF), 0)
    assert result.status == "failed"
    assert "CLOUD_KEY_MISSING" in result.error


def test_invalid_engine_rejected(data_env):
    from test_parsing import _seed_document

    doc_id = _seed_document(NATIVE_PDF)
    with pytest.raises(ParsingError) as exc:
        parse_pdf(doc_id, engine="mineru")  # mineru 已接入但未授权 → 拒绝
    assert exc.value.code == "CLOUD_CONSENT_DENIED"

    with pytest.raises(ParsingError) as exc2:
        parse_pdf(doc_id, engine="unknown-engine")
    assert exc2.value.code == "INVALID_ENGINE"
