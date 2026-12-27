"""任务包架构整改 · Provider/Adapter 层测试。

覆盖：URL 规范化（带/不带 /v1）、认证头（远程 Ollama 可选认证、占位不认证）、
统一入口（测试/发现/工具调用/业务调用共用同一 adapter）、云端 tools 探测
解析、扩展注册、配置迁移（v1/v2 → 统一 llm）。
"""

from __future__ import annotations

import json

import httpx
import pytest

from ocr_agent import config, model_config
from ocr_agent.llm_providers import (
    OllamaAdapter,
    OpenAICompatAdapter,
    get_adapter,
    register_adapter,
)


class _FakeResponse:
    def __init__(self, payload=None, status_code=200, text=""):
        self._payload = payload
        self.status_code = status_code
        self.text = text

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("err", request=None, response=None)

    def json(self) -> dict:
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


# ---------------------------------------------------------------- URL 规范化

def test_ollama_adapter_normalizes_root():
    adapter = OllamaAdapter()
    assert (adapter.chat_completions_url("http://127.0.0.1:11434")
            == "http://127.0.0.1:11434/v1/chat/completions")
    assert (adapter.chat_completions_url("http://127.0.0.1:11434/v1")
            == "http://127.0.0.1:11434/v1/chat/completions")
    assert (adapter.models_endpoint("http://192.168.1.20:11434/v1")
            == "http://192.168.1.20:11434/api/tags")
    assert (adapter.show_model_endpoint("http://127.0.0.1:11434", "m")
            == "http://127.0.0.1:11434/api/show")


def test_openai_compat_adapter_uses_user_url_verbatim():
    adapter = OpenAICompatAdapter()
    assert (adapter.chat_completions_url("https://api.siliconflow.cn/v1")
            == "https://api.siliconflow.cn/v1/chat/completions")
    assert (adapter.models_endpoint("https://api.siliconflow.cn/v1")
            == "https://api.siliconflow.cn/v1/models")


# ---------------------------------------------------------------- 认证头

def test_ollama_auth_headers_optional():
    adapter = OllamaAdapter()
    assert adapter.auth_headers("") == {}, "本机 Ollama 无需认证"
    assert adapter.auth_headers("ollama") == {}, "占位值不携带认证头"
    headers = adapter.auth_headers("remote-token-1")
    assert headers == {"Authorization": "Bearer remote-token-1"}, \
        "远程 Ollama 支持可选 Bearer 认证"


def test_cloud_auth_headers_bearer():
    adapter = OpenAICompatAdapter()
    assert adapter.auth_headers("sk-key") == {"Authorization": "Bearer sk-key"}
    assert adapter.auth_headers("") == {}


# ------------------------------------------------------- 统一入口（测试=业务）

def test_unified_entry_same_adapter_for_test_and_probe(monkeypatch):
    import httpx

    seen = []

    def post(url, json=None, headers=None, timeout=None):
        seen.append({"url": url, "tools": bool((json or {}).get("tools"))})
        if (json or {}).get("max_tokens") == 1:
            return _FakeResponse({"choices": [{"message": {"content": "ok"}}]})
        return _FakeResponse({"choices": [{"message": {"tool_calls": [
            {"function": {"name": "get_weather"}}]}}]})

    monkeypatch.setattr(httpx, "post", post)
    adapter = get_adapter("cloud")
    conn = adapter.test_connection("https://api.example.com/v1", "m", "sk")
    tools = adapter.probe_tool_call("https://api.example.com/v1", "m", "sk")
    assert seen[0]["url"] == seen[1]["url"], "连接测试与工具调用共用同一端点"
    assert seen[0]["url"] == "https://api.example.com/v1/chat/completions"
    assert conn["ok"] is True and tools["tools"] is True


def test_registry_covers_all_config_kinds():
    from ocr_agent.model_config import KINDS

    for kind in KINDS:
        adapter = get_adapter(kind)
        assert adapter.chat_completions_url("http://x").endswith(
            "/chat/completions")


def test_register_adapter_extension_point():
    class _StubAdapter(OpenAICompatAdapter):
        kind = "vendor_native"
        display_name = "Vendor 原生协议"

    register_adapter("vendor_native", _StubAdapter())
    assert get_adapter("vendor_native").display_name == "Vendor 原生协议"
    from ocr_agent.llm_providers import registered_kinds

    assert "vendor_native" in registered_kinds()


# ---------------------------------------------------------------- 工具调用探测

def test_probe_tool_call_parses_tool_calls(monkeypatch):
    import httpx

    def post(url, json=None, headers=None, timeout=None):
        assert json.get("tools"), "探测请求必须携带工具定义"
        payload = {"choices": [{"message": {"tool_calls": [
            {"function": {"name": "get_weather", "arguments": "{}"}}]}}]}
        return _FakeResponse(payload)

    monkeypatch.setattr(httpx, "post", post)
    result = OpenAICompatAdapter().probe_tool_call(
        "https://api.example.com/v1", "m", "sk")
    assert result["ok"] is True and result["tools"] is True


def test_probe_tool_call_plain_text_is_not_compatible(monkeypatch):
    import httpx

    payload = {"choices": [{"message": {"content": "北京今天晴"},
                            "finish_reason": "stop"}]}

    def post(url, json=None, headers=None, timeout=None):
        return _FakeResponse(payload)

    monkeypatch.setattr(httpx, "post", post)
    result = OpenAICompatAdapter().probe_tool_call(
        "https://api.example.com/v1", "m", "sk")
    assert result["tools"] is False
    assert "不可用" in result["message"]


def test_ollama_probe_tool_call_uses_v1_endpoint(monkeypatch):
    seen = []

    def post(url, json=None, headers=None, timeout=None):
        seen.append(url)
        payload = {"choices": [{"message": {"tool_calls": []}}]}
        return _FakeResponse(payload)

    monkeypatch.setattr(httpx, "post", post)
    OllamaAdapter().probe_tool_call("http://127.0.0.1:11434", "m", "")
    assert seen[0] == "http://127.0.0.1:11434/v1/chat/completions"


# ---------------------------------------------------------------- 配置迁移

def test_v1_config_migration_agent_entry_becomes_llm(isolated_config_dir):
    path = config.data_dir() / "config" / "models.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "agent": {"kind": "remote_ollama",
                  "base_url": "http://192.168.1.20:11434",
                  "model": "legacy-agent-model"}}), encoding="utf-8")
    loaded = model_config.load_config()
    assert loaded["llm"]["model"] == "legacy-agent-model", "旧 agent 配置迁移为 llm"
    assert config.agent_llm_model() == "legacy-agent-model"
    assert config.analysis_llm_model() == "legacy-agent-model", \
        "合同分析与 Agent 共用迁移后的统一配置"


def test_v1_config_migration_analysis_entry_as_fallback(isolated_config_dir):
    path = config.data_dir() / "config" / "models.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "analysis": {"kind": "cloud",
                     "base_url": "https://maas-api.cn-huabei-1.xf-yun.com/v2",
                     "model": "legacy-spark"}}), encoding="utf-8")
    loaded = model_config.load_config()
    assert loaded["llm"]["model"] == "legacy-spark", "无 agent 条目时用 analysis"
    assert config.analysis_llm_model() == "legacy-spark"


def test_v2_entry_without_protocol_gets_derived_on_effective(isolated_config_dir):
    path = config.data_dir() / "config" / "models.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "llm": {"kind": "remote_ollama",
                "base_url": "http://192.168.1.20:11434",
                "model": "v2-model"}}), encoding="utf-8")
    effective = model_config.effective_config("llm")
    assert effective["adapter"].protocol == "openai_compatible"
    assert effective["chat_base_url"] == "http://192.168.1.20:11434/v1"


def test_save_writes_protocol_and_provider_name(isolated_config_dir):
    model_config.save_config("llm", kind="cloud",
                             base_url="https://api.example.com/v1",
                             model="m", api_key="sk",
                             provider_name="自定义服务商")
    entry = model_config.load_config()["llm"]
    assert entry["protocol"] == "openai_compatible"
    assert entry["provider"] == "自定义服务商"


def test_agent_and_analysis_share_adapter_after_switch(isolated_config_dir):
    model_config.save_config("llm", kind="local_ollama",
                             base_url=model_config.DEFAULT_LOCAL_OLLAMA,
                             model="ollama-m")
    effective = model_config.effective_config("llm")
    assert (effective["adapter"].chat_completions_url(effective["chat_base_url"])
            == "http://127.0.0.1:11434/v1/chat/completions")
    assert config.agent_llm_base_url() == "http://127.0.0.1:11434/v1"
    assert config.analysis_llm_base_url() == "http://127.0.0.1:11434/v1"
