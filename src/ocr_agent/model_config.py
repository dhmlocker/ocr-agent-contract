"""模型配置中心（任务包 7 T7-03；任务包架构整改后委托 Provider/Adapter 层）。

两种配置类别：

- ``llm``：智能理解模型——合同分析与智能问答**共用同一配置**（任务包 8 合并）；
  来源支持本机 Ollama / 远程 Ollama / 任意 OpenAI 兼容云端接口（可扩展注册）；
- ``parse_engine``：文档识别与解析引擎（DeepSeek-OCR / MinerU / 本地 PaddleOCR），
  各引擎按其真实接口配置。

协议差异（发现/能力/调用端点）由 ``llm_providers`` 的 Adapter 统一实现，
本模块只负责配置持久化与委托；测试连接、模型发现、工具调用探测与**实际
业务调用**共用同一 adapter 入口。

持久化：``{data_dir}/config/models.json`` 只存结构化配置与凭据**引用名**；
API Key 本体存 Windows 凭据管理器（非 Windows 开发环境回退存数据目录私有
secrets 文件），绝不写入日志、报告或随仓库分发的文件。

生效路径：``config.analysis_llm_*`` / ``config.agent_llm_*`` 优先读取本配置，
未配置时回退环境变量/默认值——未配置模型不影响任何不依赖大模型的功能。

边界（如实实现）：
- Ollama 语言模型不是 OCR 引擎：本模块与 PDF 解析/OCR 链路完全无关；
- 自动发现模型 ≠ 自动下载模型：只读服务商模型列表，绝不触发下载；
- 连接测试/工具调用探测由用户主动点击触发，云端仅发送极小请求；
- 所有消息/日志均不包含 API Key。
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from ocr_agent.llm_providers import (
    ModelConfigError,
    get_adapter,
)

# 任务包 8：两大配置类别
# - "llm"：智能理解模型（合同分析 + 智能问答/Agent 默认共用同一模型）
# - "parse_engine"：文档识别与解析引擎（DeepSeek-OCR / MinerU / 本地 PaddleOCR）
PURPOSES = ("llm", "parse_engine")
KINDS = ("local_ollama", "remote_ollama", "cloud")

DEFAULT_LOCAL_OLLAMA = "http://127.0.0.1:11434"

# 用途 → 中文显示名（配置界面与日志共用）
PURPOSE_LABELS = {"llm": "智能理解模型", "parse_engine": "文档识别与解析"}

# 解析引擎支持的字段（按引擎真实接口设计，不共用同一模板）
PARSE_ENGINES = ("deepseek", "mineru", "local_paddle")
PARSE_ENGINE_LABELS = {"deepseek": "DeepSeek-OCR（云端，逐页视觉识别）",
                       "mineru": "MinerU（云端，整本解析+版面）",
                       "local_paddle": "本地 PaddleOCR（外部脚本，离线）"}
PARSE_ENGINE_FIELDS: dict[str, dict[str, dict]] = {
    "deepseek": {
        "api_base": {"label": "服务地址", "default": "https://api.siliconflow.cn/v1"},
        "model_id": {"label": "模型标识", "default": "deepseek-ai/DeepSeek-OCR"},
        "api_key": {"label": "API Key", "secret": True},
    },
    "mineru": {
        "api_base": {"label": "服务地址", "default": "https://mineru.net/api/v4"},
        "model_version": {"label": "模型版本", "default": ""},
        "token": {"label": "API Token", "secret": True},
        "enable_table": {"label": "启用表格识别", "default": True},
    },
    "local_paddle": {
        "paddle_python": {"label": "Paddle Python 解释器路径"},
        "paddle_script": {"label": "OCR 子进程脚本路径"},
    },
}

# 凭据 target（Windows 凭据管理器；配置文件只存引用名）
PARSE_SECRET_TARGETS = {"deepseek": "OcrAgent:parse_api_key",
                        "mineru": "OcrAgent:parse_api_token"}


# ModelConfigError 定义移至 llm_providers.py（适配器层），此处再导出保持兼容。
# --------------------------------------------------------------------- 路径


def _config_dir() -> Path:
    from ocr_agent import config

    return config.data_dir() / "config"


def _config_file() -> Path:
    return _config_dir() / "models.json"


def _secrets_file() -> Path:
    """非 Windows 开发环境的密钥回退文件（数据目录私有，不随仓库分发）。"""
    return _config_dir() / "secrets.json"


# ------------------------------------------------------------- 凭据存取（安全）


def _cred_write_windows(target: str, secret: str) -> bool:
    """Windows 凭据管理器写入（与既有 _cred_read 对应）。"""
    if os.name != "nt":
        return False
    import ctypes
    from ctypes import wintypes

    class CREDENTIAL(ctypes.Structure):
        _fields_ = [
            ("Flags", wintypes.DWORD),
            ("Type", wintypes.DWORD),
            ("TargetName", wintypes.LPWSTR),
            ("Comment", wintypes.LPWSTR),
            ("LastWritten", wintypes.FILETIME),
            ("CredentialBlobSize", wintypes.DWORD),
            ("CredentialBlob", ctypes.POINTER(ctypes.c_byte)),
            ("Persist", wintypes.DWORD),
            ("AttributeCount", wintypes.DWORD),
            ("Attributes", ctypes.c_void_p),
            ("TargetAlias", wintypes.LPWSTR),
            ("UserName", wintypes.LPWSTR),
        ]

    # 既有 _cred_read 按 UTF-16 读取凭据 blob（Windows 凭据管理器通用约定），
    # 写入必须使用同一编码，否则读回为乱码
    blob = secret.encode("utf-16-le")
    cred = CREDENTIAL()
    cred.Flags = 0
    cred.Type = 1  # CRED_TYPE_GENERIC
    cred.TargetName = ctypes.c_wchar_p(target)
    cred.CredentialBlobSize = len(blob)
    cred.CredentialBlob = (ctypes.c_byte * len(blob)).from_buffer_copy(blob)
    cred.Persist = 2  # CRED_PERSIST_LOCAL_MACHINE
    try:
        advapi32 = ctypes.windll.advapi32
        if not advapi32.CredWriteW(ctypes.byref(cred), 0):
            return False
        return True
    except Exception:
        return False


def _cred_delete_windows(target: str) -> bool:
    if os.name != "nt":
        return False
    import ctypes

    try:
        advapi32 = ctypes.windll.advapi32
        return bool(advapi32.CredDeleteW(ctypes.c_wchar_p(target), 1, 0))
    except Exception:
        return False


def _store_secret_at(target: str, secret: str) -> None:
    """按完整凭据 target 保存（Windows 凭据管理器优先；回退文件按 target 键存）。"""
    if os.name == "nt":
        if _cred_write_windows(target, secret):
            _set_secret_fallback(target, "")
            return
    _set_secret_fallback(target, secret)


def _load_secret_at(target: str) -> str:
    if os.name == "nt":
        from ocr_agent.parsing.cloud.deepseek_ocr import _cred_read

        stored = (_cred_read(target) or "").strip()
        if stored:
            return stored
    return _get_secret_fallback(target)


def _store_secret(purpose: str, secret: str) -> None:
    """保存 API Key（purpose → 固定 target 约定，兼容既有调用）。"""
    _store_secret_at(f"OcrAgent:{purpose}_api_key", secret)


def _load_secret(purpose: str) -> str:
    return _load_secret_at(f"OcrAgent:{purpose}_api_key")


def _set_secret_fallback(target: str, secret: str) -> None:
    secrets = {}
    path = _secrets_file()
    if path.exists():
        try:
            secrets = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            secrets = {}
    if secret:
        secrets[target] = secret
    else:
        secrets.pop(target, None)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(secrets, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    try:  # 私有文件：仅当前用户可读（POSIX；Windows 依赖目录 ACL）
        os.chmod(path, 0o600)
    except OSError:
        pass


def _get_secret_fallback(purpose: str) -> str:
    path = _secrets_file()
    if not path.exists():
        return ""
    try:
        return str(json.loads(path.read_text(encoding="utf-8")).get(purpose, "") or "")
    except ValueError:
        return ""


# --------------------------------------------------------------------- 配置读写


def load_config() -> dict:
    """读取持久化配置；返回 {"llm": {...}|None, "parse_engine": {...}|None}。

    旧版兼容（T8-03 迁移）：v1 配置里的 "agent"/"analysis" 两个用途已合并为
    "llm"——读取时若无 "llm" 则提升旧 "agent" 条目（缺省时用 "analysis"），
    旧条目保留不删除，升级不丢配置。
    """
    result: dict = {purpose: None for purpose in PURPOSES}
    path = _config_file()
    if not path.exists():
        return result
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ModelConfigError(
            "CONFIG_CORRUPT",
            f"模型配置文件损坏，请重新保存配置：{exc}") from exc
    llm = data.get("llm")
    if not (isinstance(llm, dict) and llm.get("kind") in KINDS):
        legacy = data.get("agent") or data.get("analysis")
        if isinstance(legacy, dict) and legacy.get("kind") in KINDS:
            llm = legacy
    if isinstance(llm, dict) and llm.get("kind") in KINDS:
        result["llm"] = llm
    parse_entry = data.get("parse_engine")
    if isinstance(parse_entry, dict) and (
            parse_entry.get("engine") in PARSE_ENGINES
            or isinstance(parse_entry.get("params"), dict)
            or isinstance(parse_entry.get("custom_engines"), list)):
        result["parse_engine"] = parse_entry
    return result


def save_config(purpose: str, **fields) -> dict:
    """保存配置（任务包 8 重设计）。

    - purpose="llm"：智能理解模型，签名字段 kind/base_url/model/api_key/
      provider_name（与 v1 兼容）；Key 写凭据管理器 OcrAgent:llm_api_key；
    - purpose="parse_engine"：文档识别与解析引擎，签名字段 engine + 该引擎
      的字段（PARSE_ENGINE_FIELDS 定义），Key/Token 按引擎写各自凭据 target。
    """
    if purpose not in PURPOSES:
        raise ModelConfigError("INVALID_PURPOSE", f"未知用途: {purpose!r}")
    data = _config_file()
    data.parent.mkdir(parents=True, exist_ok=True)
    current: dict = {}
    if data.exists():
        try:
            current = json.loads(data.read_text(encoding="utf-8"))
        except ValueError:
            current = {}

    if purpose == "llm":
        kind = fields.get("kind")
        if kind not in KINDS:
            raise ModelConfigError("INVALID_KIND", f"未知模型来源: {kind!r}")
        base_url = (fields.get("base_url") or "").strip().rstrip("/")
        model = (fields.get("model") or "").strip()
        api_key = str(fields.get("api_key") or "")
        if kind == "local_ollama" and not base_url:
            base_url = DEFAULT_LOCAL_OLLAMA
        if not base_url:
            raise ModelConfigError("BASE_URL_REQUIRED", "服务地址不能为空")
        if not model:
            raise ModelConfigError("MODEL_REQUIRED", "模型名称不能为空")
        if kind == "cloud" and not api_key.strip():
            if not _load_secret("llm"):
                raise ModelConfigError(
                    "API_KEY_REQUIRED",
                    "云端模型需要 API Key（本机/远程 Ollama 无需）")
        adapter = get_adapter(kind)
        entry = {
            "kind": kind,
            "protocol": adapter.protocol,
            "base_url": base_url,
            "model": model,
            # 服务商名称仅用于展示标识（用户可自由填写），不据此判断协议
            "provider": (fields.get("provider_name") or "").strip()
            or default_provider(kind, base_url),
        }
        current["llm"] = entry
        if kind == "cloud":
            _store_secret("llm", api_key.strip())
        else:
            _store_secret("llm", "")
            if os.name == "nt":
                _cred_delete_windows("OcrAgent:llm_api_key")
    elif purpose == "parse_engine":
        save_engine_params(fields.get("engine", ""), dict(fields))
        current = load_config()
        return current.get("parse_engine") or {}
    data.write_text(json.dumps(current, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    return current.get(purpose) or {}


# ------------------------------------------------- 解析引擎配置（v3：实例化）

_BUILTIN_PARSE_ENGINE_IDS = ("local", "deepseek", "mineru")


def _parse_engine_state() -> dict:
    """读取并归一化 parse_engine 配置（v2 平铺/v3 实例化自动迁移）。"""
    data = _config_file()
    state: dict = {"engine": "", "params": {}, "custom_engines": []}
    if not data.exists():
        return state
    try:
        raw = json.loads(data.read_text(encoding="utf-8"))
    except ValueError:
        raw = {}
    entry = raw.get("parse_engine") or {}
    if entry.get("engine"):
        state["engine"] = str(entry["engine"])
    params = entry.get("params")
    if isinstance(params, dict):
        state["params"] = {k: dict(v) for k, v in params.items()
                           if isinstance(v, dict)}
    elif entry.get("engine") in _BUILTIN_PARSE_ENGINE_IDS:
        # v2 平铺迁移：{engine, api_base, ...} → params[engine]
        fields = {k: v for k, v in entry.items() if k != "engine"}
        state["params"][str(entry["engine"])] = fields
    customs = entry.get("custom_engines")
    if isinstance(customs, list):
        state["custom_engines"] = [dict(c) for c in customs
                                   if isinstance(c, dict) and c.get("id")]
    return state


def _write_parse_engine_state(state: dict) -> None:
    """写入 parse_engine 状态（合并保留同文件中的 llm 等其他配置）。"""
    data = _config_file()
    data.parent.mkdir(parents=True, exist_ok=True)
    current: dict = {}
    if data.exists():
        try:
            current = json.loads(data.read_text(encoding="utf-8"))
        except ValueError:
            current = {}
    current["parse_engine"] = state
    data.write_text(json.dumps(current, ensure_ascii=False, indent=1),
                    encoding="utf-8")


def get_parse_engine_config() -> dict:
    """解析引擎配置（v3 归一化）：{"engine", "params", "custom_engines"}。"""
    return _parse_engine_state()


def save_parse_engine_selection(engine_id: str) -> None:
    state = _parse_engine_state()
    state["engine"] = engine_id
    _write_parse_engine_state(state)


def save_engine_params(engine_id: str, fields: dict) -> dict:
    """保存内置解析引擎参数（local/deepseek/mineru）。密钥写凭据存储。"""
    from ocr_agent.model_config import PARSE_ENGINE_FIELDS  # noqa: F401 沿用字段模板
    from ocr_agent.model_config import PARSE_ENGINE_FIELDS as _fields

    state = _parse_engine_state()
    spec = _fields.get(engine_id)
    if spec is None:
        raise ModelConfigError("INVALID_ENGINE", f"未知解析引擎: {engine_id!r}")
    saved: dict = {}
    for field_name, rule in spec.items():
        if rule.get("secret"):
            value = str(fields.get(field_name) or "").strip()
            if not value:
                value = _load_secret(f"parse_{engine_id}_{field_name}")
            _store_secret(f"parse_{engine_id}_{field_name}", value)
            continue
        saved[field_name] = fields.get(field_name, rule.get("default"))
    state.setdefault("params", {})[engine_id] = saved
    state["engine"] = engine_id  # 保存参数同时设为当前选择引擎（兼容 v2 语义）
    _write_parse_engine_state(state)
    return saved


def list_custom_parse_engines() -> list[dict]:
    return _parse_engine_state().get("custom_engines") or []


def get_custom_parse_engine(engine_id: str) -> dict | None:
    """自定义引擎实例（含 API Key——adapter 运行时使用，仅内存）。"""
    for instance in list_custom_parse_engines():
        if instance.get("id") == engine_id:
            merged = dict(instance)
            merged["api_key"] = _load_secret(f"parse_{engine_id}_api_key")
            return merged
    return None


def add_custom_parse_engine(*, display_name: str, api_base: str,
                            model_id: str, api_key: str = "",
                            prompt: str = "") -> dict:
    import uuid

    if not display_name.strip():
        raise ModelConfigError("NAME_REQUIRED", "引擎名称不能为空")
    if not api_base.strip():
        raise ModelConfigError("BASE_URL_REQUIRED", "服务地址不能为空")
    if not model_id.strip():
        raise ModelConfigError("MODEL_REQUIRED", "模型 ID 不能为空")
    state = _parse_engine_state()
    engine_id = f"ce-{uuid.uuid4().hex[:10]}"
    instance = {"id": engine_id,
                "display_name": display_name.strip(),
                "api_base": api_base.strip().rstrip("/"),
                "model_id": model_id.strip(),
                "prompt": prompt.strip()}
    state.setdefault("custom_engines", []).append(instance)
    _write_parse_engine_state(state)
    _store_secret(f"parse_{engine_id}_api_key", api_key.strip())
    return instance


def update_custom_parse_engine(engine_id: str, *, display_name: str = "",
                               api_base: str = "", model_id: str = "",
                               api_key: str = "", prompt: str = "") -> dict | None:
    state = _parse_engine_state()
    for instance in state.get("custom_engines") or []:
        if instance.get("id") != engine_id:
            continue
        if display_name.strip():
            instance["display_name"] = display_name.strip()
        if api_base.strip():
            instance["api_base"] = api_base.strip().rstrip("/")
        if model_id.strip():
            instance["model_id"] = model_id.strip()
        if prompt.strip():
            instance["prompt"] = prompt.strip()
        if api_key.strip():
            _store_secret(f"parse_{engine_id}_api_key", api_key.strip())
        _write_parse_engine_state(state)
        return dict(instance)
    return None


def delete_custom_parse_engine(engine_id: str) -> bool:
    state = _parse_engine_state()
    engines = state.get("custom_engines") or []
    remaining = [c for c in engines if c.get("id") != engine_id]
    if len(remaining) == len(engines):
        return False
    state["custom_engines"] = remaining
    if state.get("engine") == engine_id:
        state["engine"] = ""
    _write_parse_engine_state(state)
    # 删除实例时正确清理其凭据引用
    _store_secret(f"parse_{engine_id}_api_key", "")
    return True


def clear_config(purpose: str) -> None:
    if purpose not in PURPOSES:
        raise ModelConfigError("INVALID_PURPOSE", f"未知用途: {purpose!r}")
    data = _config_file()
    if data.exists():
        try:
            current = json.loads(data.read_text(encoding="utf-8"))
        except ValueError:
            current = {}
        current.pop(purpose, None)
        data.write_text(json.dumps(current, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    if purpose == "llm":
        _store_secret("llm", "")
        if os.name == "nt":
            _cred_delete_windows("OcrAgent:llm_api_key")
    else:
        for engine in PARSE_ENGINES:
            for field_name, rule in PARSE_ENGINE_FIELDS[engine].items():
                if rule.get("secret"):
                    _store_secret(f"parse_{engine}_{field_name}", "")


def effective_parse_engine() -> dict | None:
    """生效的解析引擎配置（v3：params/custom_engines，含密钥，仅内存）。"""
    state = _parse_engine_state()
    engine = state.get("engine")
    if not engine:
        return None
    if engine in PARSE_ENGINE_FIELDS:
        result: dict = {"engine": engine}
        secrets: dict = {}
        for field_name, rule in PARSE_ENGINE_FIELDS[engine].items():
            if rule.get("secret"):
                value = _load_secret_at(f"OcrAgent:parse_{engine}_{field_name}")
                if not value and engine in PARSE_SECRET_TARGETS:
                    value = _load_secret_at(PARSE_SECRET_TARGETS[engine])
                secrets[field_name] = value
            else:
                result[field_name] = state.get("params", {}).get(engine, {}).get(
                    field_name, rule.get("default"))
        result["secret"] = secrets
        return result
    # 自定义引擎实例
    for instance in state.get("custom_engines") or []:
        if instance.get("id") == engine:
            merged = dict(instance)
            merged["api_key"] = _load_secret_at(f"OcrAgent:parse_{engine}_api_key")
            merged["secret"] = {"api_key": merged["api_key"]}
            return merged
    return None


def parse_engine_field(engine: str, field_name: str) -> str | None:
    """单个解析引擎字段的生效值（v3 params → 凭据 → v2 旧凭据 → None）。"""

    if engine not in PARSE_ENGINE_FIELDS or field_name not in PARSE_ENGINE_FIELDS[engine]:
        return None
    if PARSE_ENGINE_FIELDS[engine][field_name].get("secret"):
        value = _load_secret_at(f"OcrAgent:parse_{engine}_{field_name}")
        if value:
            return value
        legacy = PARSE_SECRET_TARGETS.get(engine)
        return (_load_secret_at(legacy) if legacy else None)
    state = _parse_engine_state()
    entry = state.get("params", {}).get(engine) or {}
    if field_name in entry:
        value = entry.get(field_name)
        if value not in (None, ""):
            return str(value)
    # v2 平铺迁移回退
    data = _config_file()
    if data.exists():
        try:
            legacy_entry = json.loads(data.read_text(encoding="utf-8")).get(
                "parse_engine") or {}
        except ValueError:
            return None
        if legacy_entry.get("engine") == engine:
            value = legacy_entry.get(field_name)
            if value not in (None, ""):
                return str(value)
    return None


def default_provider(kind: str, base_url: str) -> str:
    if kind in ("local_ollama", "remote_ollama"):
        return "Ollama"
    from ocr_agent.config import _provider_for

    return _provider_for(base_url)


# ------------------------------------------------- 与现有模型函数的生效集成


def _openai_base(root: str) -> str:
    """Ollama 根地址 → OpenAI 兼容端点根（/v1）；云端地址原样。"""
    if root.rstrip("/").endswith("/v1"):
        return root.rstrip("/")
    return root.rstrip("/") + "/v1"


def effective_config(purpose: str) -> dict | None:
    """某用途的生效模型配置（含凭据解析，仅内存）；未配置返回 None。

    返回 {"kind","chat_base_url","model","provider","api_key"}：
    - Ollama：chat_base_url = 根地址 + /v1（OpenAI 兼容端点），api_key 为占位；
    - cloud：chat_base_url = 用户配置的接口地址，api_key 从凭据存储读取
      （v2 统一存 OcrAgent:llm_api_key；v1 迁移兼容旧 analysis/agent target）。
    """
    if purpose not in PURPOSES:
        raise ModelConfigError("INVALID_PURPOSE", f"未知用途: {purpose!r}")
    entry = load_config().get(purpose)
    if not entry:
        return None
    kind = entry["kind"]
    adapter = get_adapter(kind)
    root = entry["base_url"]
    provider = (entry.get("provider")
                or default_provider(kind, root))
    if kind in ("local_ollama", "remote_ollama"):
        return {"kind": kind, "protocol": adapter.protocol,
                "adapter": adapter, "chat_base_url": _openai_base(root),
                "model": entry["model"], "provider": provider,
                "api_key": "ollama"}
    api_key = _load_secret("llm")
    if not api_key:  # v1 迁移兼容：旧用途凭据 target
        for legacy in ("agent", "analysis"):
            api_key = _load_secret(legacy)
            if api_key:
                break
    return {"kind": kind, "protocol": adapter.protocol, "adapter": adapter,
            "chat_base_url": root, "model": entry["model"],
            "provider": provider, "api_key": api_key}


def ollama_server_root(chat_base_url: str) -> str | None:
    """由生效 chat_base_url 还原 Ollama 根地址（发现/能力探测用）。"""
    root = chat_base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    if "11434" in root or "ollama" in root.lower():
        return root
    return None


# ------------------------------------------------------------- 发现与能力探测
# （架构整改：实现委托给 llm_providers 的 Adapter——测试、配置中心与实际
#   业务调用共用同一协议入口，不再各有一份实现。）


def list_ollama_models(base_url: str, api_key: str = "",
                       timeout_s: float = 10.0) -> list[str]:
    """Ollama 模型发现（委托 OllamaAdapter：GET /api/tags，绝不触发下载）。"""
    from ocr_agent.llm_providers import get_adapter

    return get_adapter("local_ollama").list_models(base_url, api_key, timeout_s)


def list_cloud_models(base_url: str, api_key: str,
                      timeout_s: float = 10.0) -> list[str]:
    """云端模型发现（委托 OpenAICompatAdapter：GET /v1/models；
    不支持的服务商抛 UnsupportedCapability——界面提示手动填写模型 ID）。"""
    from ocr_agent.llm_providers import get_adapter

    return get_adapter("cloud").list_models(base_url, api_key, timeout_s)


def ollama_model_capabilities(base_url: str, model: str,
                              api_key: str = "",
                              timeout_s: float = 10.0) -> dict:
    """Ollama 声明能力探测（委托 OllamaAdapter：POST /api/show）。"""
    from ocr_agent.llm_providers import get_adapter

    return get_adapter("local_ollama").probe_capabilities(
        base_url, model, api_key, timeout_s)


def probe_cloud_tools(base_url: str, model: str, api_key: str,
                      timeout_s: float = 30.0) -> dict:
    """云端工具调用能力单独探测（委托 OpenAICompatAdapter；
    普通文本生成成功不等同于工具调用兼容——本探测发送真实 tools 请求）。"""
    from ocr_agent.llm_providers import get_adapter

    return get_adapter("cloud").probe_tool_call(base_url, model, api_key,
                                                timeout_s)


def test_connection(kind: str, base_url: str, model: str, api_key: str = "",
                    timeout_s: float = 20.0) -> dict:
    """连接测试（委托对应 adapter：与业务调用同一协议实现）。"""
    from ocr_agent.llm_providers import get_adapter

    return get_adapter(kind).test_connection(base_url, model, api_key,
                                             timeout_s)
