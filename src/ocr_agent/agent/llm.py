"""Agent 的 LLM 决策层客户端（SiliconFlow /chat/completions，OpenAI 兼容）。

复用既有约定：
- 密钥：``resolve_deepseek_key``（环境变量优先、Windows 凭据管理器兜底）；
  密钥只存在于内存与单次请求头，不打印、不落盘、不进日志；
- ``trust_env=False``：不经系统代理；
- 不自动重试：每次调用都可能产生费用，失败如实报错；
- 测试注入：可替换 ``transport``（仅脚本化"决策层"——工具链路永远真实执行）。
"""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import httpx

from ocr_agent import config
from ocr_agent.parsing.cloud.deepseek_ocr import resolve_deepseek_key
from ocr_agent.llm_providers import get_adapter


def _default_adapter_for(api_base: str | None):
    """未显式指定 adapter 时按 Base URL 特征推导（/v1=OpenAI 兼容；
    :11434 或 ollama 字样 = Ollama——避免用户误填 /v1 时端点拼接错误）。"""
    base = (api_base or config.agent_llm_base_url() or "").lower()
    if "11434" in base or "ollama" in base:
        from ocr_agent.llm_providers import OllamaAdapter

        return OllamaAdapter()
    from ocr_agent.llm_providers import OpenAICompatAdapter

    return OpenAICompatAdapter()

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)
_MOCK_ENV = "OCR_AGENT_LLM_MOCK_SCRIPT"  # 测试钩子：脚本化决策层（工具仍真实执行）

# 凭据指引（按服务商）：401 时如实告知用户应检查哪个凭据来源
_CREDENTIAL_HINTS = {
    "spark": ("讯飞星辰 Spark", "凭据管理器 OcrAgent:spark_api_key 或环境变量 "
              "OCR_AGENT_SPARK_API_KEY / OCR_AGENT_ANALYSIS_LLM_KEY"),
    "siliconflow": ("硅基流动", "凭据管理器 OcrAgent:deepseek_api_key 或环境变量 "
                    "SILICONFLOW_API_KEY / OCR_AGENT_DEEPSEEK_API_KEY"),
}


def resolve_agent_llm_key() -> str | None:
    """按当前配置的服务商解析 Agent 决策模型密钥（配置中心优先）。

    任务包7：用户在模型配置中心保存的配置优先——Ollama 无需密钥（返回占位），
    云端配置的 Key 存于凭据管理器 OcrAgent:agent_api_key；未配置时回退
    既有链路（讯飞 spark 凭据 / SiliconFlow 密钥）。
    """
    from ocr_agent import model_config

    saved = model_config.effective_config("llm")
    if saved is not None:
        return saved["api_key"] or None
    base = (config.agent_llm_base_url() or "").lower()
    if "xf-yun" in base or "xfyun" in base:
        from ocr_agent.analysis.llm_extract import resolve_analysis_llm_key
        return resolve_analysis_llm_key()
    return resolve_deepseek_key()


def credential_hint() -> tuple[str, str]:
    """当前配置对应的服务商名称与凭据来源提示（错误信息与授权展示共用）。"""
    base = (config.agent_llm_base_url() or "").lower()
    if "xf-yun" in base or "xfyun" in base:
        return _CREDENTIAL_HINTS["spark"]
    if "siliconflow" in base:
        return _CREDENTIAL_HINTS["siliconflow"]
    return (config.agent_llm_provider(),
            "环境变量或凭据管理器中该服务商的 API 密钥")


class LlmError(RuntimeError):
    """LLM 决策调用的稳定错误。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass
class LlmReply:
    content: str          # 原始文本
    model: str
    elapsed_s: float
    total_tokens: int


class LlmClient:
    """对话式补全客户端（一次调用一轮决策）。"""

    def __init__(self, *, api_base: str | None = None, model: str | None = None,
                 api_key: str | None = None, timeout_s: float = 60.0,
                 max_tokens: int | None = None, adapter=None) -> None:
        # 任务包架构整改：端点拼接与认证头统一由 Provider/Adapter 提供——
        # 测试、配置中心与实际业务调用共用同一协议实现。
        self.adapter = adapter or _default_adapter_for(api_base)
        self.api_base = (api_base or config.agent_llm_base_url()).rstrip("/")
        self.model_id = model or config.agent_llm_model()
        self._api_key = api_key
        self.timeout_s = timeout_s
        self.max_tokens = max_tokens
        self._client = httpx.Client(timeout=timeout_s, trust_env=False)
        self._mock_replies: list[str] | None = None
        self._mock_index = 0

    def close(self) -> None:
        self._client.close()

    def endpoint(self) -> str:
        return self.adapter.chat_completions_url(self.api_base)

    def auth_headers(self, api_key: str) -> dict:
        return self.adapter.auth_headers(api_key)

    supports_cancel = True
    supports_stream = True

    def _post_with_cancel(self, payload: dict, api_key: str, cancel_check):
        """发请求；给出 cancel_check 时可在等待中立即中断（最多等 0.2s）。"""
        headers = self.auth_headers(api_key)
        if cancel_check is None:
            try:
                return self._client.post(self.endpoint(), json=payload,
                                         headers=headers), None
            except httpx.TimeoutException as exc:
                return None, LlmError("LLM_TIMEOUT",
                                      f"LLM 请求超时（不自动重试）: {exc}")
            except httpx.HTTPError as exc:
                return None, LlmError("LLM_NETWORK",
                                      f"LLM 网络错误（不自动重试）: {exc}")

        import threading

        box: dict = {}
        client = httpx.Client(timeout=self.timeout_s, trust_env=False)

        def _post() -> None:
            try:
                box["response"] = client.post(self.endpoint(), json=payload,
                                              headers=headers)
            except BaseException as exc:  # noqa: BLE001 - 主线程分类处理
                box["error"] = exc

        thread = threading.Thread(target=_post, daemon=True)
        thread.start()
        while thread.is_alive():
            thread.join(0.2)
            if cancel_check():
                try:
                    client.close()  # 中断在途请求
                except Exception:
                    pass
                return None, LlmError("LLM_CANCELLED", "用户取消，已中断模型请求")
        client.close()
        exc = box.get("error")
        if exc is not None:
            if isinstance(exc, httpx.TimeoutException):
                return None, LlmError("LLM_TIMEOUT",
                                      f"LLM 请求超时（不自动重试）: {exc}")
            if isinstance(exc, httpx.HTTPError):
                return None, LlmError("LLM_NETWORK",
                                      f"LLM 网络错误（不自动重试）: {exc}")
            raise exc
        return box.get("response"), None

    def _chat_stream(self, payload: dict, api_key: str, cancel_check,
                     started: float) -> LlmReply:
        """流式接收：首个 token 很快到达，读间隔小；取消在下个分片立即生效。"""
        import time as _time

        payload = dict(payload, stream=True)
        # 读超时只约束"两个分片之间的间隔"，因此可以比整包等待短得多
        timeout = httpx.Timeout(self.timeout_s, connect=15.0, read=45.0)
        pieces: list[str] = []
        tokens = 0
        stop = threading.Event()
        aborted = {"cancel": False}
        with httpx.Client(timeout=timeout, trust_env=False) as client:

            def _watchdog() -> None:
                """主线程可能阻塞在等分片上；这里独立轮询取消并强行断开连接。"""
                while not stop.is_set():
                    if cancel_check is not None and cancel_check():
                        aborted["cancel"] = True
                        try:
                            client.close()
                        except Exception:
                            pass
                        return
                    stop.wait(0.1)

            watcher = (threading.Thread(target=_watchdog, daemon=True)
                       if cancel_check is not None else None)
            if watcher is not None:
                watcher.start()
            try:
                with client.stream("POST", self.endpoint(), json=payload,
                                   headers=self.auth_headers(api_key)) as response:
                    if response.status_code in (401, 403):
                        provider, hint = credential_hint()
                        raise LlmError(
                            "LLM_AUTH",
                            f"LLM 认证失败（HTTP {response.status_code}）："
                            f"请检查 {provider} 密钥（{hint}）")
                    if response.status_code == 429:
                        raise LlmError("LLM_RATE_LIMIT", "LLM 限流（HTTP 429）")
                    if response.status_code >= 400:
                        body = response.read().decode("utf-8", "replace")[:200]
                        raise LlmError(f"LLM_HTTP_{response.status_code}",
                                       f"LLM 错误: {body}")
                    for line in response.iter_lines():
                        if cancel_check is not None and cancel_check():
                            raise LlmError("LLM_CANCELLED", "用户取消，已中断模型请求")
                        if not line:
                            continue
                        data = line[5:].strip() if line.startswith("data:") else line.strip()
                        if not data or data == "[DONE]":
                            continue
                        try:
                            chunk = json.loads(data)
                        except ValueError:
                            continue
                        choices = chunk.get("choices") or []
                        if choices:
                            choice = choices[0] or {}
                            delta = choice.get("delta") or {}
                            piece = delta.get("content") or ""
                            if not piece:
                                # 服务端忽略了 stream：返回的是非流式整包
                                message = choice.get("message") or {}
                                piece = message.get("content") or ""
                            if not piece:
                                piece = choice.get("text") or ""
                            if piece:
                                pieces.append(piece)
                        usage = chunk.get("usage") or {}
                        if usage.get("total_tokens"):
                            tokens = int(usage["total_tokens"])
            except httpx.TimeoutException as exc:
                if aborted["cancel"]:
                    raise LlmError("LLM_CANCELLED", "用户取消，已中断模型请求") from exc
                raise LlmError("LLM_TIMEOUT",
                               f"LLM 流式读取超时: {exc}") from exc
            except LlmError:
                # 已分类的错误（认证/限流/取消）原样上抛，不得被二次包装成
                # LLM_NETWORK 掩盖真实原因
                raise
            except (httpx.HTTPError, RuntimeError) as exc:
                if aborted["cancel"]:
                    raise LlmError("LLM_CANCELLED", "用户取消，已中断模型请求") from exc
                raise LlmError("LLM_NETWORK", f"LLM 网络错误: {exc}") from exc
            finally:
                stop.set()
        return LlmReply(content="".join(pieces), model=self.model_id,
                        elapsed_s=round(_time.perf_counter() - started, 3),
                        total_tokens=tokens)

    def chat(self, messages: list[dict], temperature: float = 0.2,
             cancel_check=None, stream: bool = False) -> LlmReply:
        import time as _time

        started = _time.perf_counter()
        if self._mock_replies is None:
            mock_path = (os.environ.get(_MOCK_ENV) or "").strip()
            if mock_path:
                # 测试钩子：按调用序返回脚本化决策（零网络请求）；
                # 仅替代 LLM 决策层——工具链路仍由引擎真实执行。
                self._mock_replies = json.loads(
                    Path(mock_path).read_text(encoding="utf-8"))
        if self._mock_replies is not None:
            index = min(self._mock_index, len(self._mock_replies) - 1)
            self._mock_index += 1
            entry = self._mock_replies[index]
            if not isinstance(entry, str):
                # 脚本条目允许直接写 JSON 对象（决策 dict → 文本）
                entry = json.dumps(entry, ensure_ascii=False)
            return LlmReply(content=entry,
                            model="mock-script", elapsed_s=0.0,
                            total_tokens=0)
        api_key = self._api_key if self._api_key is not None \
            else resolve_agent_llm_key()
        if not api_key:
            provider, hint = credential_hint()
            raise LlmError(
                "LLM_KEY_MISSING",
                f"LLM API Key 未配置（{provider}：{hint}）")
        payload: dict = {"model": self.model_id, "messages": messages,
                         "temperature": temperature}
        if self.max_tokens:
            payload["max_tokens"] = int(self.max_tokens)
        if stream:
            return self._chat_stream(payload, api_key, cancel_check, started)
        response, post_error = self._post_with_cancel(payload, api_key,
                                                      cancel_check)
        if post_error is not None:
            raise post_error
        elapsed = round(_time.perf_counter() - started, 3)
        if response.status_code in (401, 403):
            provider, hint = credential_hint()
            raise LlmError(
                "LLM_AUTH",
                f"LLM 认证失败（HTTP {response.status_code}）："
                f"请检查 {provider} 密钥（{hint}）")
        if response.status_code == 429:
            raise LlmError("LLM_RATE_LIMIT", "LLM 限流（HTTP 429），不自动重发")
        if response.status_code >= 400:
            raise LlmError(f"LLM_HTTP_{response.status_code}",
                           f"LLM 错误: {response.text[:200]}")
        try:
            body = response.json()
            content = body["choices"][0]["message"].get("content", "") or ""
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LlmError("LLM_PROTOCOL", "响应缺少 choices[0].message.content") from exc
        usage = body.get("usage") or {}
        return LlmReply(content=content, model=self.model_id,
                        elapsed_s=elapsed,
                        total_tokens=int(usage.get("total_tokens", 0) or 0))


def describe_llm_call(goal: str, max_rounds: int) -> dict:
    """一次 Agent 大模型调用的透明信息（授权展示与授权记录共用同一来源）。

    与 OCR 云端解析相互独立：不同用途、不同模型、不同发送范围。
    """
    return {
        "provider": config.agent_llm_provider(),
        "model": config.agent_llm_model(),
        "endpoint": f"{config.agent_llm_base_url()}/chat/completions",
        "purpose": "Agent 智能助手：大模型多轮决策与问答（区别于 OCR 文字识别）",
        "payload_summary": ("用户目标文本 + 工具执行结果摘要（检索引文、字段/问答片段等"
                            "文档内容节选，单轮最多数千字）；不发送整份文档"),
        "max_rounds": int(max_rounds),
        "cost_note": "每轮一次对话调用，可能产生模型服务费用",
    }


def validate_agent_llm_consent(consent: object, *, goal: str) -> list[str]:
    """Agent 任务随带的大模型外发授权校验；返回问题列表（空 = 通过）。

    授权与当次任务绑定：服务商/模型/目标/调用上限都必须一致，且仅对本次
    任务有效（授权记录随任务参数保存，不做任何永久授权）。OCR 云端解析的
    授权（validate_task_consent）不能替代本校验。
    """
    if not isinstance(consent, dict):
        return ["缺少大模型外发授权记录（llm_consent）"]
    problems: list[str] = []
    if consent.get("granted") is not True:
        problems.append("授权未确认（granted != true）")
    if consent.get("provider") != config.agent_llm_provider():
        problems.append(f"授权服务商与当前配置不一致: {consent.get('provider')!r}")
    if consent.get("model") != config.agent_llm_model():
        problems.append(f"授权模型与当前配置不一致: {consent.get('model')!r}")
    if str(consent.get("goal") or "") != str(goal):
        problems.append("授权目标与本次任务目标不一致")
    rounds = consent.get("max_rounds")
    limit = config.agent_max_rounds()
    if not isinstance(rounds, int) or not 1 <= rounds <= limit:
        problems.append(f"授权调用上限非法: {rounds!r}（应为 1–{limit}）")
    if not consent.get("granted_at"):
        problems.append("缺少授权时间（granted_at）")
    return problems


def parse_decision(content: str) -> dict:
    """把 LLM 输出解析为决策 JSON（容忍 markdown 代码围栏）。

    返回 {"thought", "tool", "params"} 或 {"thought", "final"}；
    解析失败抛 LlmError（由引擎作为一轮错误反馈回 LLM）。
    """
    text = _FENCE.sub("", content.strip()).strip()
    try:
        data = json.loads(text)
    except ValueError as exc:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            try:
                data = json.loads(text[start:end + 1])
            except ValueError:
                raise LlmError("DECISION_PARSE",
                               "决策输出不是合法 JSON") from exc
        else:
            raise LlmError("DECISION_PARSE",
                           "决策输出不是合法 JSON") from exc
    if not isinstance(data, dict):
        raise LlmError("DECISION_PARSE", "决策输出必须是 JSON 对象")
    if "final" in data:
        final = data["final"]
        if not isinstance(final, dict) or not str(final.get("answer", "")).strip():
            raise LlmError("DECISION_PARSE", "final.answer 不能为空")
        return data
    if not data.get("tool"):
        raise LlmError("DECISION_PARSE", "缺少 tool 字段（或 final）")
    data.setdefault("params", {})
    if not isinstance(data["params"], dict):
        raise LlmError("DECISION_PARSE", "params 必须是对象")
    return data
