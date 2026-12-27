"""任务包3 · 模型服务商配置与密钥解析（离线；不发起真实请求）。

覆盖：讯飞星辰 Spark 的 base_url/model/provider 推导、授权信息中的端点与模型、
密钥解析优先级（环境变量 → Windows 凭据管理器）、凭据读取实现回归。
"""

from __future__ import annotations

import os

import pytest

from ocr_agent import config
from ocr_agent.analysis.llm_extract import (
    analysis_llm_base_url,
    analysis_llm_model,
    analysis_llm_provider,
    build_analysis_consent,
    describe_analysis_llm_call,
    resolve_analysis_llm_key,
    validate_analysis_llm_consent,
)


def test_default_provider_is_xfyun_spark(monkeypatch):
    for name in ("OCR_AGENT_LLM_BASE_URL", "OCR_AGENT_LLM_MODEL",
                 "OCR_AGENT_ANALYSIS_LLM_BASE_URL",
                 "OCR_AGENT_ANALYSIS_LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    assert analysis_llm_base_url() == "https://maas-api.cn-huabei-1.xf-yun.com/v2"
    assert analysis_llm_model() == "spark-x2.6"
    assert "讯飞星辰" in analysis_llm_provider()


def test_provider_mapping_follows_base_url(monkeypatch):
    monkeypatch.setenv("OCR_AGENT_ANALYSIS_LLM_BASE_URL",
                       "https://api.siliconflow.cn/v1")
    assert "SiliconFlow" in config._provider_for(config.analysis_llm_base_url())
    monkeypatch.setenv("OCR_AGENT_ANALYSIS_LLM_BASE_URL",
                       "https://maas-api.cn-huabei-1.xf-yun.com/v2")
    assert "讯飞星辰" in config._provider_for(config.analysis_llm_base_url())


def test_analysis_model_can_be_overridden(monkeypatch):
    monkeypatch.setenv("OCR_AGENT_ANALYSIS_LLM_MODEL", "spark-x2.6-preview")
    assert analysis_llm_model() == "spark-x2.6-preview"
    monkeypatch.delenv("OCR_AGENT_ANALYSIS_LLM_MODEL")
    assert analysis_llm_model() == config.agent_llm_model()


def test_consent_records_endpoint_and_model(monkeypatch):
    monkeypatch.delenv("OCR_AGENT_ANALYSIS_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("OCR_AGENT_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("OCR_AGENT_ANALYSIS_LLM_MODEL", raising=False)
    monkeypatch.delenv("OCR_AGENT_LLM_MODEL", raising=False)
    info = describe_analysis_llm_call(document_name="合同", parse_run_id="pr-1",
                                      document_id="doc-1")
    assert info["endpoint"] == ("https://maas-api.cn-huabei-1.xf-yun.com/v2/"
                               "chat/completions")
    assert info["model"] == "spark-x2.6"
    consent = build_analysis_consent(info)
    assert validate_analysis_llm_consent(consent, document_id="doc-1",
                                         parse_run_id="pr-1") == []
    # 模型换了但沿用旧授权 → 必须拒绝（防止"授权 A 却调用 B"）
    monkeypatch.setenv("OCR_AGENT_ANALYSIS_LLM_MODEL", "other-model")
    assert validate_analysis_llm_consent(consent, document_id="doc-1",
                                         parse_run_id="pr-1")


def test_key_resolution_prefers_environment(monkeypatch):
    monkeypatch.setenv("OCR_AGENT_ANALYSIS_LLM_KEY", "env-key-123")
    assert resolve_analysis_llm_key() == "env-key-123"
    monkeypatch.delenv("OCR_AGENT_ANALYSIS_LLM_KEY")
    monkeypatch.setenv("OCR_AGENT_SPARK_API_KEY", "spark-key-456")
    assert resolve_analysis_llm_key() == "spark-key-456"
    monkeypatch.delenv("OCR_AGENT_SPARK_API_KEY")
    # 其余环境变量/凭据都不保证存在：只断言"不抛异常"
    assert isinstance(resolve_analysis_llm_key(), (str, type(None)))


@pytest.mark.skipif(os.name != "nt", reason="Windows 凭据管理器")
def test_credential_roundtrip_in_windows_store():
    """回归：CredReadW 的 argtypes 缺失会导致读到 0 长度（历史缺陷）。"""
    import ctypes
    from ctypes import wintypes

    from ocr_agent.parsing.cloud.deepseek_ocr import _cred_read

    class CREDENTIAL(ctypes.Structure):
        _fields_ = [
            ("Flags", wintypes.DWORD), ("Type", wintypes.DWORD),
            ("TargetName", wintypes.LPWSTR), ("Comment", wintypes.LPWSTR),
            ("LastWritten", wintypes.FILETIME),
            ("CredentialBlobSize", wintypes.DWORD),
            ("CredentialBlob", ctypes.POINTER(ctypes.c_byte)),
            ("Persist", wintypes.DWORD), ("AttributeCount", wintypes.DWORD),
            ("Attributes", ctypes.c_void_p), ("TargetAlias", wintypes.LPWSTR),
            ("UserName", wintypes.LPWSTR),
        ]

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    target = "OcrAgent:test_credential_roundtrip"
    secret = "test-secret-值"
    blob = secret.encode("utf-16-le")
    buf = ctypes.create_string_buffer(blob, len(blob))
    cred = CREDENTIAL()
    cred.Type = 1
    cred.TargetName = target
    cred.CredentialBlobSize = len(blob)
    cred.CredentialBlob = ctypes.cast(buf, ctypes.POINTER(ctypes.c_byte))
    cred.Persist = 2
    cred.UserName = "test"
    try:
        assert advapi32.CredWriteW(ctypes.byref(cred), 0), "写入测试凭据失败"
        assert _cred_read(target) == secret
    finally:
        advapi32.CredDeleteW(target, 1, 0)
