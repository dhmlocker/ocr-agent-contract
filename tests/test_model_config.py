"""任务包 7 · T7-03 模型配置中心测试。

覆盖：三种来源配置持久化、两种独立用途、API Key 凭据存储（不落明文文件）、
Ollama 模型自动发现（mock 网络，绝不下载）、能力探测（tools 不具备时不得
显示为 Agent 完全可用）、连接测试的错误分支、配置切换后台真实生效。
"""

from __future__ import annotations

import json

import pytest

from ocr_agent import config, model_config
from ocr_agent.model_config import ModelConfigError


@pytest.fixture(autouse=True)
def _clear_machine_global_credentials(isolated_config_dir):
    """Windows 凭据管理器是机器级全局存储，测试间必须清理（隔离密钥状态）。"""
    from ocr_agent.model_config import PARSE_ENGINE_FIELDS, PARSE_ENGINES

    targets = ["llm", "agent", "analysis"]
    for engine in PARSE_ENGINES:
        for field_name, rule in PARSE_ENGINE_FIELDS[engine].items():
            if rule.get("secret"):
                targets.append(f"parse_{engine}_{field_name}")
    for target in targets:
        model_config._store_secret(target, "")
    yield
    for target in targets:
        model_config._store_secret(target, "")


def test_save_and_load_roundtrip(isolated_config_dir):
    entry = model_config.save_config(
        "llm", kind="local_ollama",
        base_url="",  # 本机 Ollama 默认地址补全
        model="qwen2.5:7b")
    assert entry["base_url"] == model_config.DEFAULT_LOCAL_OLLAMA
    loaded = model_config.load_config()
    assert loaded["llm"]["kind"] == "local_ollama"
    assert loaded["llm"]["model"] == "qwen2.5:7b"
    assert loaded["parse_engine"] is None


def test_two_categories_independent_configs(isolated_config_dir):
    """T8-02：解析引擎与智能理解模型两类配置相互独立。"""
    model_config.save_config("llm", kind="local_ollama",
                             base_url=model_config.DEFAULT_LOCAL_OLLAMA,
                             model="qwen2.5:7b")
    model_config.save_config("parse_engine", engine="deepseek",
                             api_base="https://api.example.com/v1",
                             model_id="deepseek-ai/DeepSeek-OCR",
                             api_key="sk-parse-secret-9")
    loaded = model_config.load_config()
    assert loaded["llm"]["model"] == "qwen2.5:7b"
    assert loaded["parse_engine"]["engine"] == "deepseek"
    # v3：按引擎实例化存储（params[engine]），密钥不落配置文件
    assert (loaded["parse_engine"]["params"]["deepseek"]["api_base"]
            == "https://api.example.com/v1")


def test_api_key_never_written_to_config_file(isolated_config_dir):
    model_config.save_config("llm", kind="cloud",
                             base_url="https://api.example.com/v1",
                             model="test-model", api_key="sk-VERY-SECRET-42")
    raw = (config.data_dir() / "config" / "models.json").read_text(
        encoding="utf-8")
    assert "sk-VERY-SECRET-42" not in raw, "API Key 明文不得进入配置文件"
    assert "api_key_target" not in raw, "v2 配置固定凭据约定，不再存 target 字段"
    # 凭据存储可读回（Windows 凭据管理器或私有回退文件）
    assert model_config._load_secret("llm") == "sk-VERY-SECRET-42"


def test_cloud_requires_api_key(isolated_config_dir):
    with pytest.raises(ModelConfigError) as exc:
        model_config.save_config("llm", kind="cloud",
                                 base_url="https://api.example.com/v1",
                                 model="m", api_key="")
    assert exc.value.code == "API_KEY_REQUIRED"


def test_validation_errors(isolated_config_dir):
    with pytest.raises(ModelConfigError):
        model_config.save_config("bad-purpose", kind="cloud",
                                 base_url="https://x/v1", model="m",
                                 api_key="k")
    with pytest.raises(ModelConfigError):
        model_config.save_config("llm", kind="bad-kind",
                                 base_url="https://x", model="m")
    with pytest.raises(ModelConfigError):
        model_config.save_config("llm", kind="cloud",
                                 base_url="", model="m", api_key="k")
    with pytest.raises(ModelConfigError):
        model_config.save_config("llm", kind="cloud",
                                 base_url="https://x/v1", model="", api_key="k")


def test_clear_config_removes_entry_and_secret(isolated_config_dir):
    model_config.save_config("llm", kind="cloud",
                             base_url="https://api.example.com/v1",
                             model="m", api_key="sk-clear-me")
    model_config.clear_config("llm")
    assert model_config.load_config()["parse_engine"] is None
    assert model_config._load_secret("llm") == ""


def test_effective_config_ollama_maps_openai_endpoint(isolated_config_dir):
    model_config.save_config("llm", kind="remote_ollama",
                             base_url="http://192.168.1.20:11434",
                             model="qwen2.5:14b")
    effective = model_config.effective_config("llm")
    assert effective["chat_base_url"] == "http://192.168.1.20:11434/v1"
    assert effective["model"] == "qwen2.5:14b"
    assert effective["api_key"] == "ollama"


def test_config_functions_prefer_saved_config(isolated_config_dir, monkeypatch):
    """保存配置后 config.* 必须使用新模型（切换真实生效），未配置时回退默认。"""
    monkeypatch.setenv("OCR_AGENT_LLM_BASE_URL", "https://env-fallback.example/v1")
    monkeypatch.setenv("OCR_AGENT_LLM_MODEL", "env-model")
    assert config.agent_llm_model() == "env-model", "未配置时应回退环境变量"

    model_config.save_config("llm", kind="remote_ollama",
                             base_url="http://192.168.1.20:11434",
                             model="saved-agent-model")
    assert config.agent_llm_base_url() == "http://192.168.1.20:11434/v1"
    assert config.agent_llm_model() == "saved-agent-model"
    assert "Ollama" in config.agent_llm_provider()

    model_config.clear_config("llm")
    assert config.agent_llm_model() == "env-model", "清除后回退环境变量"


def test_unified_llm_config_serves_both_purposes(isolated_config_dir):
    """T8-03：合同分析与智能问答共用统一智能理解模型（最后一次保存生效）。"""
    model_config.save_config("llm", kind="local_ollama",
                             base_url=model_config.DEFAULT_LOCAL_OLLAMA,
                             model="unified-local-model")
    assert config.agent_llm_model() == "unified-local-model"
    assert config.analysis_llm_model() == "unified-local-model"
    model_config.save_config("llm", kind="cloud",
                             base_url="https://maas-api.cn-huabei-1.xf-yun.com/v2",
                             model="unified-cloud-model", api_key="sk-a")
    assert config.agent_llm_model() == "unified-cloud-model"
    assert config.analysis_llm_model() == "unified-cloud-model"
    assert config.agent_llm_base_url() == \
        "https://maas-api.cn-huabei-1.xf-yun.com/v2"


def test_corrupt_config_raises_clear_error(isolated_config_dir):
    path = config.data_dir() / "config" / "models.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ModelConfigError) as exc:
        model_config.load_config()
    assert exc.value.code == "CONFIG_CORRUPT"


# ------------------------------------------------- 发现/能力/连接测试（mock 网络）


class _FakeResponse:
    def __init__(self, payload=None, status_code=200, text=""):
        self._payload = payload
        self.status_code = status_code
        self.text = text

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            import httpx

            raise httpx.HTTPStatusError("err", request=None, response=None)

    def json(self) -> dict:
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class _FakeHttpx:
    """替代 httpx.get/post 的最小桩。"""

    def __init__(self, get_result=None, post_result=None, get_error=None,
                 post_error=None):
        self.get_result = get_result
        self.post_result = post_result
        self.get_error = get_error
        self.post_error = post_error
        self.calls: list[dict] = []

    def get(self, url, headers=None, timeout=None):
        self.calls.append({"url": url, "headers": headers})
        if self.get_error is not None:
            raise self.get_error
        return self.get_result

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append({"url": url, "json": json, "headers": headers})
        if self.post_error is not None:
            raise self.post_error
        return self.post_result


def test_ollama_discovery_lists_models(monkeypatch, isolated_config_dir):
    import httpx

    fake = _FakeHttpx(get_result=_FakeResponse({"models": [
        {"name": "qwen2.5:7b", "size": 4700000000},
        {"name": "llama3.2:3b", "size": 3200000000}]}))
    monkeypatch.setattr(httpx, "get", fake.get)
    models = model_config.list_ollama_models("http://127.0.0.1:11434")
    # 任务包架构整改：发现返回模型 ID 字符串列表（真实 /api/tags 名称）
    assert models == ["qwen2.5:7b", "llama3.2:3b"]
    assert fake.calls[0]["url"].endswith("/api/tags")


def test_ollama_unreachable_raises_clear_error(monkeypatch, isolated_config_dir):
    import httpx

    fake = _FakeHttpx(get_error=httpx.ConnectError("refused"))
    monkeypatch.setattr(httpx, "get", fake.get)
    with pytest.raises(ModelConfigError) as exc:
        model_config.list_ollama_models("http://127.0.0.1:11434")
    # 任务包架构整改：adapter 统一错误码
    assert exc.value.code == "DISCOVERY_REQUEST_FAILED"
    assert "无法连接" in exc.value.message


def test_agent_capability_without_tools_is_not_fully_available(
        monkeypatch, isolated_config_dir):
    """不具备工具调用能力的模型：连接测试如实标记，不得显示为 Agent 完全可用。"""
    import httpx

    def get(url, headers=None, timeout=None):
        return _FakeResponse({"models": [{"name": "no-tools-model"}]})

    def post(url, json=None, headers=None, timeout=None):
        return _FakeResponse({"capabilities": ["completion"]})

    monkeypatch.setattr(httpx, "get", get)
    monkeypatch.setattr(httpx, "post", post)
    result = model_config.test_connection(
        "local_ollama", "http://127.0.0.1:11434", "no-tools-model")
    assert result["ok"] is True
    assert result["tools"] is False
    assert "工具调用" in result["message"], "必须在消息中说明工具调用不可用"


def test_agent_capability_with_tools_reported(monkeypatch, isolated_config_dir):
    import httpx

    monkeypatch.setattr(httpx, "get", lambda url, headers=None, timeout=None:
                        _FakeResponse({"models": [{"name": "tools-model"}]}))
    monkeypatch.setattr(httpx, "post", lambda url, json=None, headers=None,
                        timeout=None:
                        _FakeResponse({"capabilities": ["completion", "tools"],
                                       "context_length": 32768}))
    result = model_config.test_connection(
        "local_ollama", "http://127.0.0.1:11434", "tools-model")
    assert result["tools"] is True
    assert result["context_length"] == 32768


def test_connection_test_reports_missing_model(monkeypatch, isolated_config_dir):
    import httpx

    monkeypatch.setattr(httpx, "get", lambda url, headers=None, timeout=None:
                        _FakeResponse({"models": [{"name": "other-model"}]}))
    result = model_config.test_connection(
        "local_ollama", "http://127.0.0.1:11434", "wanted-model")
    assert result["ok"] is False
    assert "不在已安装列表" in result["message"]


def test_cloud_connection_test_sends_minimal_request(monkeypatch,
                                                     isolated_config_dir):
    """云端连接测试只发送一条极小请求（max_tokens=1），凭据进请求头。"""
    import httpx

    fake = _FakeHttpx(post_result=_FakeResponse(
        {"choices": [{"message": {"content": "pong"}}]}))
    monkeypatch.setattr(httpx, "post", fake.post)
    result = model_config.test_connection(
        "cloud", "https://api.example.com/v1", "test-model",
        api_key="sk-test-key")
    assert result["ok"] is True
    call = fake.calls[0]
    assert call["url"] == "https://api.example.com/v1/chat/completions"
    assert call["json"]["max_tokens"] == 1
    assert call["json"]["messages"][0]["content"] == "ping"


def test_cloud_connection_auth_failure_message(monkeypatch, isolated_config_dir):
    import httpx

    monkeypatch.setattr(httpx, "post", lambda url, json=None, headers=None,
                        timeout=None: _FakeResponse(status_code=401))
    result = model_config.test_connection(
        "cloud", "https://api.example.com/v1", "m", api_key="bad")
    assert result["ok"] is False
    assert "401" in result["message"] and "API Key" in result["message"]


def test_cloud_connection_never_logs_key(monkeypatch, isolated_config_dir):
    """连接测试的消息/返回值不得包含 API Key。"""
    import httpx

    monkeypatch.setattr(httpx, "post", lambda url, json=None, headers=None,
                        timeout=None: _FakeResponse(status_code=401))
    result = model_config.test_connection(
        "cloud", "https://api.example.com/v1", "m",
        api_key="sk-LEAK-CHECK-77")
    assert "sk-LEAK-CHECK-77" not in json.dumps(result)


@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


def test_settings_dialog_saves_and_applies(isolated_config_dir, qapp):
    """设置对话框闭环：UI 保存 → 配置文件落盘 → config.* 立即使用新模型。"""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
    from ocr_agent.gui.model_settings import ModelSettingsDialog

    dialog = ModelSettingsDialog()
    llm_tab = dialog.llm_tab
    llm_tab.kind_combo.setCurrentText("远程 Ollama")
    llm_tab.base_url_input.setText("http://192.168.1.20:11434")
    llm_tab.model_combo.setCurrentText("qwen2.5:14b")
    llm_tab.save()
    # 再保存云端配置覆盖（统一模型：最后一次保存生效）
    llm_tab.kind_combo.setCurrentText("云端兼容接口（Spark 等）")
    llm_tab.base_url_input.setText("https://maas-api.cn-huabei-1.xf-yun.com/v2")
    llm_tab.model_combo.setCurrentText("spark-x2.6")
    llm_tab.api_key_input.setText("sk-dialog-88")
    llm_tab.save()

    assert config.agent_llm_model() == "spark-x2.6"
    assert config.analysis_llm_model() == "spark-x2.6"
    assert config.analysis_llm_base_url() == "https://maas-api.cn-huabei-1.xf-yun.com/v2"
    assert model_config._load_secret("llm") == "sk-dialog-88"
    # 密钥不落配置文件
    raw = (config.data_dir() / "config" / "models.json").read_text(encoding="utf-8")
    assert "sk-dialog-88" not in raw


def test_dialog_warns_when_agent_model_lacks_tools(isolated_config_dir, qapp,
                                                   monkeypatch):
    """无工具调用能力的 Agent 模型：提示可见，不得显示为完全可用。"""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
    from ocr_agent.gui.model_settings import ModelSettingsDialog
    import httpx

    def get(url, headers=None, timeout=None):
        return _FakeResponse({"models": [{"name": "no-tools"}]})

    def post(url, json=None, headers=None, timeout=None):
        return _FakeResponse({"capabilities": ["completion"]})

    monkeypatch.setattr(httpx, "get", get)
    monkeypatch.setattr(httpx, "post", post)
    dialog = ModelSettingsDialog()
    llm_tab = dialog.llm_tab
    llm_tab.kind_combo.setCurrentText("本机 Ollama")
    llm_tab.model_combo.setCurrentText("no-tools")
    llm_tab._on_test()
    assert llm_tab.test_result["tools"] is False
    assert "工具调用" in llm_tab.hint_label.text()


def test_cloud_tools_probe_detects_tool_calls(monkeypatch, isolated_config_dir):
    """T8-02：云端工具调用能力单独探测——返回 tool_calls 才算兼容。"""
    import httpx

    def post(url, json=None, headers=None, timeout=None):
        assert json.get("tools"), "探测请求必须携带工具定义"
        assert json["max_tokens"] <= 400
        return _FakeResponse({"choices": [{"message": {
            "tool_calls": [{"function": {"name": "get_weather"}}]}}]})

    monkeypatch.setattr(httpx, "post", post)
    result = model_config.probe_cloud_tools(
        "https://api.example.com/v1", "tools-model", "sk-probe")
    assert result["ok"] is True and result["tools"] is True


def test_cloud_tools_probe_reports_incompatibility(monkeypatch,
                                                   isolated_config_dir):
    import httpx

    def post(url, json=None, headers=None, timeout=None):
        return _FakeResponse({"choices": [{"message": {"content": "今天晴天"},
                                           "finish_reason": "stop"}]})

    monkeypatch.setattr(httpx, "post", post)
    result = model_config.probe_cloud_tools(
        "https://api.example.com/v1", "no-tools-model", "sk-probe")
    assert result["tools"] is False
    assert "不可用" in result["message"]


def test_settings_dialog_has_two_categories(isolated_config_dir, qapp):
    """T8-02：配置中心两大类别（文档识别与解析 / 智能理解模型）。"""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
    from ocr_agent.gui.model_settings import ModelSettingsDialog

    dialog = ModelSettingsDialog()
    assert dialog.tabs.count() == 2
    assert dialog.tabs.tabText(0) == "文档识别与解析"
    assert dialog.tabs.tabText(1) == "智能理解模型"
    # 解析引擎按引擎动态字段（不共用模板）
    assert dialog.parse_tab.engine_combo.count() == 3
    dialog.parse_tab.engine_combo.setCurrentIndex(1)  # MinerU
    assert "token" in dialog.parse_tab._inputs["mineru"], "MinerU 按 Token 配置"
    dialog.parse_tab.engine_combo.setCurrentIndex(2)  # 本地 PaddleOCR
    assert "paddle_script" in dialog.parse_tab._inputs["local_paddle"],         "本地 OCR 按外部脚本路径配置"


def test_cloud_models_discovery_openai_protocol(monkeypatch, isolated_config_dir):
    """云端模型发现走 OpenAI 兼容 GET /v1/models（不用 Ollama /api/tags）。"""
    import httpx

    calls = []

    def get(url, headers=None, timeout=None):
        calls.append({"url": url, "headers": headers})
        return _FakeResponse({"data": [{"id": "deepseek-ai/DeepSeek-OCR"},
                                       {"id": "Qwen/Qwen2.5-72B"}]})

    monkeypatch.setattr(httpx, "get", get)
    models = model_config.list_cloud_models(
        "https://api.siliconflow.cn/v1", "sk-cloud-key")
    assert models == ["deepseek-ai/DeepSeek-OCR", "Qwen/Qwen2.5-72B"]
    assert calls[0]["url"] == "https://api.siliconflow.cn/v1/models"
    assert calls[0]["headers"]["Authorization"] == "Bearer sk-cloud-key"


def test_cloud_models_discovery_unsupported_provider(monkeypatch,
                                                     isolated_config_dir):
    """服务商不支持模型发现 → 明确报错提示手动填写模型 ID。"""
    import httpx

    monkeypatch.setattr(httpx, "get", lambda url, headers=None, timeout=None:
                        _FakeResponse(status_code=404))
    with pytest.raises(ModelConfigError) as exc:
        model_config.list_cloud_models("https://maas-api.cn-huabei-1.xf-yun.com/v2",
                                       "spark-token")
    assert "手动填写模型 ID" in exc.value.message


def test_settings_dialog_cloud_kind_clears_ollama_default(isolated_config_dir,
                                                          qapp):
    """修复验收：切到云端接口后不得残留 Ollama 本地默认地址 127.0.0.1:11434。"""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
    from ocr_agent.gui.model_settings import ModelSettingsDialog

    dialog = ModelSettingsDialog()
    tab = dialog.llm_tab
    tab.kind_combo.setCurrentText("本机 Ollama")
    assert tab.base_url_input.text() == model_config.DEFAULT_LOCAL_OLLAMA
    tab.kind_combo.setCurrentText("云端兼容接口（Spark 等）")
    assert "11434" not in tab.base_url_input.text(), \
        "云端配置不得残留 Ollama 本地默认地址"
    assert tab.base_url_input.text() == "", "云端地址应为空待用户填写"
    # 切回本机 Ollama → 默认地址恢复
    tab.kind_combo.setCurrentText("本机 Ollama")
    assert tab.base_url_input.text() == model_config.DEFAULT_LOCAL_OLLAMA


def test_settings_dialog_discover_button_works_for_cloud(isolated_config_dir,
                                                         qapp, monkeypatch):
    """云端来源下「发现模型」走 /v1/models 并填充下拉（不是 Ollama /api/tags）。"""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    import httpx

    _app = QApplication.instance() or QApplication([])
    from ocr_agent.gui.model_settings import ModelSettingsDialog

    seen = []

    def get(url, headers=None, timeout=None):
        seen.append(url)
        return _FakeResponse({"data": [{"id": "cloud-model-a"}]})

    monkeypatch.setattr(httpx, "get", get)
    dialog = ModelSettingsDialog()
    tab = dialog.llm_tab
    tab.kind_combo.setCurrentText("云端兼容接口（Spark 等）")
    tab.base_url_input.setText("https://api.siliconflow.cn/v1")
    tab.api_key_input.setText("sk-ui-test")
    tab._on_discover()
    assert seen and seen[0].endswith("/models"), "云端发现必须请求 /v1/models"
    assert tab.model_combo.currentText() == "cloud-model-a"
