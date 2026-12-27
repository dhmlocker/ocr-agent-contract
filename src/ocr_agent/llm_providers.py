"""LLM Provider/Adapter 层（任务包：配置中心架构整改）。

职责：把"模型来源"（本机 Ollama / 远程 Ollama / 通用云端 OpenAI 兼容接口）
的协议差异收敛到可注册的 Adapter 中——模型发现、能力探测、连接测试、
工具调用探测与**实际业务调用**共用同一 adapter 入口，测试与业务不再各走
一套协议实现。

设计约定：
- 本版仅实现 OpenAI 兼容协议（Ollama 与云端都经其 /v1 端点调用）；
  新增其他协议 = 新增一个 Adapter 子类并 `register_adapter` 注册，不改动
  调用方与 GUI；
- 服务商名称仅用于展示与标识，**不据此判断协议**；
- 不把任何服务商/模型名单硬编码进本模块；模型发现真实请求服务商接口，
  不支持发现时抛 `UnsupportedCapability`（界面提示手动填写模型 ID）；
- API Key 只经 `auth_headers` 进入请求头，不出现在错误消息与日志中。

Base URL 规范化（用户可能填写带或不带 `/v1` 的地址）：
- OpenAI 兼容：**原样使用**用户输入（主流服务商地址已含 `/v1`），端点在
  其后拼接 `/chat/completions`、`/models`——不做自作聪明的 `/v1` 补全
  （部分网关使用 `/v2` 或无版本前缀）；
- Ollama：根地址约定（如 `http://host:11434`）；用户误填 `/v1` 或 `/api`
  尾缀时自动剥离后再拼接，避免双路径错误。
"""

from __future__ import annotations

import httpx

PROTOCOL_OPENAI_COMPAT = "openai_compatible"

# Agent 工具调用探测使用的极小工具定义（真实 tools 协议请求）
_TOOL_PROBE_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "查询指定城市的天气",
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string"}},
                       "required": ["city"]},
    },
}


class ModelConfigError(RuntimeError):
    """模型配置/调用的稳定错误（code 用于上层与测试断言）。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def _auth_headers(api_key: str) -> dict:
    """Bearer 认证头；Key 为空时不携带（本机 Ollama 通常无需认证）。"""
    key = (api_key or "").strip()
    return {"Authorization": f"Bearer {key}"} if key else {}


def _parse_chat_response(response) -> dict:
    """解析 OpenAI 兼容 chat 响应；返回 choices[0]（失败抛稳定错误）。"""
    try:
        payload = response.json()
        choices = payload.get("choices")
    except ValueError as exc:
        raise ModelConfigError("PROTOCOL_ERROR",
                               "服务返回了非 JSON 响应（接口不兼容）") from exc
    if not isinstance(choices, list) or not choices:
        raise ModelConfigError("PROTOCOL_ERROR", "响应缺少 choices（接口不兼容）")
    return choices[0]


class UnsupportedCapability(ModelConfigError):
    """服务商不支持某能力（如模型发现）；界面据此提示手动填写。"""

    def __init__(self, message: str) -> None:
        super().__init__("MODELS_DISCOVERY_UNSUPPORTED", message)


class ProviderAdapter:
    """协议适配器基类：一个来源类型一个实例（可注册扩展）。"""

    kind = ""
    display_name = ""
    protocol = PROTOCOL_OPENAI_COMPAT
    requires_auth = True           # 是否需要 API Key（Ollama 本机=False）

    # ---- 必须由子类实现的端点 ----

    def chat_completions_url(self, base_url: str) -> str:
        """实际业务调用端点（与测试共用同一拼接）。"""
        raise NotImplementedError

    def models_endpoint(self, base_url: str) -> str:
        """模型发现端点。"""
        raise NotImplementedError

    def show_model_endpoint(self, base_url: str, model: str) -> str | None:
        """模型详情/声明能力端点；不支持返回 None。"""
        return None

    # ---- 统一实现（测试与业务共用） ----

    def auth_headers(self, api_key: str) -> dict:
        if not self.requires_auth:
            return {}
        return _auth_headers(api_key)

    def list_models(self, base_url: str, api_key: str,
                    timeout_s: float = 10.0) -> list[str]:
        """模型发现：真实请求服务商模型列表，返回模型 ID。不支持时抛
        UnsupportedCapability（界面提示手动填写模型 ID）。"""
        url = self.models_endpoint(base_url)
        try:
            response = httpx.get(url, headers=self.auth_headers(api_key),
                                 timeout=timeout_s)
        except httpx.HTTPError as exc:
            raise ModelConfigError(
                "DISCOVERY_REQUEST_FAILED",
                f"模型列表请求失败（{url}）：{type(exc).__name__}——"
                "请手动填写模型 ID") from exc
        if response.status_code in (401, 403):
            raise ModelConfigError(
                "AUTH_FAILED", "模型列表请求认证失败（401/403）——请核对 API Key")
        if response.status_code >= 400:
            raise UnsupportedCapability(
                f"服务商不支持模型列表（HTTP {response.status_code}）——"
                "请手动填写模型 ID")
        try:
            payload = response.json()
        except ValueError as exc:
            raise UnsupportedCapability(
                "模型列表返回非 JSON 响应——请手动填写模型 ID") from exc
        items = payload.get("data") if isinstance(payload, dict) else payload
        if not isinstance(items, list):
            raise UnsupportedCapability(
                "模型列表响应格式不符合约定——请手动填写模型 ID")
        return [str(item.get("id") if isinstance(item, dict) else item)
                for item in items if item]

    def test_connection(self, base_url: str, model: str, api_key: str,
                        timeout_s: float = 20.0) -> dict:
        """连接测试：真实发送一条 max_tokens=1 的极小请求（凭据/模型/协议验证）。"""
        headers = self.auth_headers(api_key)
        payload = {"model": model,
                   "messages": [{"role": "user", "content": "ping"}],
                   "max_tokens": 1, "stream": False}
        try:
            response = httpx.post(self.chat_completions_url(base_url),
                                  json=payload, headers=headers,
                                  timeout=timeout_s)
        except httpx.TimeoutException:
            return {"ok": False, "message": "连接测试超时（服务无响应）",
                    "tools": None, "context_length": None}
        except httpx.HTTPError as exc:
            return {"ok": False,
                    "message": f"无法连接服务: {type(exc).__name__}",
                    "tools": None, "context_length": None}
        if response.status_code in (401, 403):
            return {"ok": False,
                    "message": ("认证失败（HTTP 401/403）：API Key 无效或无权限"),
                    "tools": None, "context_length": None}
        if response.status_code == 404:
            return {"ok": False,
                    "message": ("接口或模型不存在（HTTP 404）：请核对接口地址与模型 ID"),
                    "tools": None, "context_length": None}
        if response.status_code == 429:
            return {"ok": True,
                    "message": "服务可达但触发限流（429）：凭据有效，稍后重试即可",
                    "tools": None, "context_length": None}
        if response.status_code >= 400:
            return {"ok": False,
                    "message": (f"服务错误（HTTP {response.status_code}）："
                                f"{response.text[:160]}"),
                    "tools": None, "context_length": None}
        try:
            _parse_chat_response(response)
        except ModelConfigError as exc:
            return {"ok": False, "message": exc.message, "tools": None,
                    "context_length": None}
        return {"ok": True,
                "message": "连接成功（已发送一条极小测试请求）。",
                "tools": None, "context_length": None}

    def probe_tool_call(self, base_url: str, model: str, api_key: str,
                        timeout_s: float = 30.0) -> dict:
        """工具调用能力探测：真实发送带工具定义的请求；普通文本成功不算兼容。"""
        headers = self.auth_headers(api_key)
        payload = {
            "model": model,
            "messages": [{"role": "user",
                          "content": "请调用 get_weather 工具查询北京天气"}],
            "tools": [_TOOL_PROBE_TOOL],
            "tool_choice": "auto",
            "max_tokens": 200,
            "stream": False,
        }
        try:
            response = httpx.post(self.chat_completions_url(base_url),
                                  json=payload, headers=headers,
                                  timeout=timeout_s)
        except httpx.TimeoutException:
            return {"ok": False, "tools": None, "message": "工具调用探测超时"}
        except httpx.HTTPError as exc:
            return {"ok": False, "tools": None,
                    "message": f"工具调用探测请求失败: {type(exc).__name__}"}
        try:
            choice = _parse_chat_response(response)
        except ModelConfigError as exc:
            return {"ok": False, "tools": None, "message": exc.message}
        message = choice.get("message") or {}
        has_tool_call = bool(message.get("tool_calls"))
        if has_tool_call:
            return {"ok": True, "tools": True,
                    "message": "模型正确返回了工具调用请求（Agent 兼容）。"}
        finish = str(choice.get("finish_reason") or "")
        return {"ok": True, "tools": False,
                "message": (f"模型未发起工具调用（finish_reason={finish or '无'}）"
                            "——该模型可能不支持 tools 参数，Agent 工具调用不可用。")}


class OllamaAdapter(ProviderAdapter):
    """Ollama 适配器（本机/远程共用；远程支持可选 Bearer 认证）。

    端点：发现 GET {root}/api/tags · 能力 POST {root}/api/show ·
    调用 POST {root}/v1/chat/completions（OpenAI 兼容，含 tools）。
    """

    kind = "ollama"
    display_name = "Ollama"
    requires_auth = False  # 认证可选：api_key 非空时才携带 Bearer

    @staticmethod
    def normalize_root(base_url: str) -> str:
        """根地址规范化：剥离误填的 /v1、/api/chat 等尾缀。"""
        root = (base_url or "").strip().rstrip("/")
        for suffix in ("/v1/chat/completions", "/v1/chat", "/v1/completions",
                       "/v1", "/api"):
            if root.endswith(suffix):
                root = root[: -len(suffix)]
        return root

    def chat_completions_url(self, base_url: str) -> str:
        return self.normalize_root(base_url) + "/v1/chat/completions"

    def models_endpoint(self, base_url: str) -> str:
        return self.normalize_root(base_url) + "/api/tags"

    def show_model_endpoint(self, base_url: str, model: str) -> str:
        return self.normalize_root(base_url) + "/api/show"

    def auth_headers(self, api_key: str) -> dict:
        key = (api_key or "").strip()
        if not key or key == "ollama":  # 占位值 = 无认证
            return {}
        return _auth_headers(key)

    def list_models(self, base_url: str, api_key: str,
                    timeout_s: float = 10.0) -> list[str]:
        """模型发现：GET /api/tags（真实请求已安装模型，绝不触发下载）。"""
        url = self.models_endpoint(base_url)
        try:
            response = httpx.get(url, headers=self.auth_headers(api_key),
                                 timeout=timeout_s)
        except httpx.HTTPError as exc:
            raise ModelConfigError(
                "DISCOVERY_REQUEST_FAILED",
                f"无法连接 Ollama 服务（{url}）：{type(exc).__name__}") from exc
        if response.status_code >= 400:
            raise ModelConfigError(
                "HTTP_ERROR", f"Ollama 服务错误（HTTP {response.status_code}）")
        try:
            payload = response.json()
        except ValueError as exc:
            raise ModelConfigError("PROTOCOL_ERROR",
                                   "Ollama 返回了非 JSON 响应") from exc
        return [str(item.get("name")) for item in payload.get("models") or []
                if item.get("name")]

    def test_connection(self, base_url: str, model: str, api_key: str,
                        timeout_s: float = 20.0) -> dict:
        """Ollama 连接测试：连通性 + 已装模型核对 + /api/show 能力声明。"""
        try:
            models = self.list_models(base_url, api_key, timeout_s=timeout_s)
        except ModelConfigError as exc:
            return {"ok": False, "message": exc.message, "tools": None,
                    "context_length": None}
        if model and model not in models:
            close = ", ".join(models[:8]) or "（无已安装模型）"
            return {"ok": False,
                    "message": f"服务可达，但模型 {model!r} 不在已安装列表中。"
                               f"已安装：{close}",
                    "tools": None, "context_length": None}
        tools = None
        context_length = None
        if model:
            try:
                caps = self.probe_capabilities(base_url, model, api_key,
                                               timeout_s=timeout_s)
                tools = "tools" in caps["capabilities"]
                context_length = caps["context_length"]
            except ModelConfigError as exc:
                return {"ok": True,
                        "message": f"服务可达，但能力查询失败：{exc.message}",
                        "tools": None, "context_length": None}
        message = f"Ollama 连接成功，发现 {len(models)} 个已安装模型。"
        if tools is False:
            message += "注意：该模型未声明工具调用能力，Agent 工具调用不可用。"
        elif tools:
            message += "模型声明支持工具调用。"
        return {"ok": True, "message": message, "tools": tools,
                "context_length": context_length}

    def probe_capabilities(self, base_url: str, model: str, api_key: str,
                           timeout_s: float = 10.0) -> dict:
        """声明能力探测：POST /api/show（tools/上下文长度）。"""
        url = self.show_model_endpoint(base_url, model)
        try:
            response = httpx.post(url, json={"model": model},
                                  headers=self.auth_headers(api_key),
                                  timeout=timeout_s)
        except httpx.HTTPError as exc:
            raise ModelConfigError(
                "CAPABILITY_PROBE_FAILED",
                f"无法查询模型能力（{url}）：{type(exc).__name__}") from exc
        if response.status_code >= 400:
            raise ModelConfigError(
                "CAPABILITY_PROBE_FAILED",
                f"模型能力查询失败（HTTP {response.status_code}）")
        try:
            payload = response.json()
        except ValueError as exc:
            raise ModelConfigError("PROTOCOL_ERROR",
                                   "能力查询返回非 JSON") from exc
        return {"capabilities": [str(c) for c in payload.get("capabilities") or []],
                "context_length": int(payload.get("context_length") or 0) or None}


class OpenAICompatAdapter(ProviderAdapter):
    """通用云端 OpenAI 兼容适配器：任意符合协议的服务商均可接入。"""

    kind = "cloud"
    display_name = "OpenAI 兼容接口"
    requires_auth = True

    def chat_completions_url(self, base_url: str) -> str:
        return base_url.rstrip("/") + "/chat/completions"

    def models_endpoint(self, base_url: str) -> str:
        return base_url.rstrip("/") + "/models"

    def probe_capabilities(self, base_url: str, model: str, api_key: str,
                           timeout_s: float = 10.0) -> dict:
        # OpenAI 兼容协议无统一能力端点：如实报告不支持声明式探测
        raise ModelConfigError(
            "CAPABILITY_PROBE_UNSUPPORTED",
            "该协议不提供声明式能力探测；请使用「检测工具调用」实测兼容性")


# 注册表：配置 kind → adapter 实例
# （local_ollama 与 remote_ollama 共用 OllamaAdapter；未来新增协议 =
#   新增 Adapter 子类 + register_adapter，不改动调用方与 GUI）
_ollama_adapter = OllamaAdapter()
_cloud_adapter = OpenAICompatAdapter()
_REGISTRY: dict[str, ProviderAdapter] = {
    "local_ollama": _ollama_adapter,
    "remote_ollama": _ollama_adapter,
    "cloud": _cloud_adapter,
}


def register_adapter(kind: str, adapter: ProviderAdapter) -> None:
    """注册新的协议适配器（扩展点；不改动调用方与 GUI）。"""
    _REGISTRY[kind] = adapter


def get_adapter(kind: str) -> ProviderAdapter:
    adapter = _REGISTRY.get(kind)
    if adapter is None:
        raise ModelConfigError("UNKNOWN_KIND", f"未知的模型来源: {kind!r}")
    return adapter


def registered_kinds() -> list[str]:
    return list(_REGISTRY)
