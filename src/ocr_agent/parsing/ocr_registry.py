"""OCR 引擎注册表（任务包架构整改：文档识别与解析的可扩展引擎层）。

统一管理引擎标识、显示名称、配置字段、能力声明与调用入口：

- 内置引擎：``local``（本地 OCR 外部脚本，支持混合型按页回退）·
  ``deepseek``（云端逐页视觉识别，grounding 坐标）·
  ``mineru``（云端整本解析+版面，保留自有调用方式不被破坏）；
- 自定义引擎：用户在配置中心添加的 OpenAI 兼容视觉接口实例
  （``custom:<id>``），逐页图像 + 用户提示词 → markdown 文本，
  **无 grounding 坐标**——Evidence 降级为页级定位（page_only），不伪造；
- 视觉能力验证：自定义引擎必须通过**实际图片请求**验证（画布颜色问答）；
  模型发现只提供模型 ID，不等于视觉能力。

调用入口统一：``parse_pdf`` 的识别阶段按 engine_id 从本注册表取
``EngineSpec.run(ctx)``——配置中心与业务调用共用同一引擎实现。
引擎参数（内置引擎的连接字段）持久化在 model_config 的 parse_engine v3
状态里（params/custom_engines）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from ocr_agent.model_config import ModelConfigError

# 自定义引擎 id 前缀（parse_pdf engine 参数与 API 防重复守卫使用）
CUSTOM_ENGINE_PREFIX = "custom:"
# 内置引擎 id（runner._BUILTIN_PARSE_ENGINE_IDS 同源）
BUILTIN_PARSE_ENGINE_IDS = ("local", "deepseek", "mineru")


@dataclass
class ParseStageContext:
    """识别阶段的共享上下文：parse_pdf 构建，引擎入口填充/回写。

    parse_pdf 阶段三（IR 组装）消费：native_nodes / cloud_pages /
    scan_indexes / ocr_result / page_statuses / page_origin / page_notes /
    failed_pages / document_error / cloud_client_used。
    """

    engine: str
    document: dict
    pdf_path: Any                  # Path
    requested: list
    run_dir: Any                   # Path
    ocr_images_dir: Any            # Path
    raw: dict
    page_geometry: dict
    page_statuses: dict            # {"0": "ok"/"ocr_pending"/"failed"}（回写）
    failed_pages: list             # （回写）
    page_notes: dict               # {page_index: [notes]}（回写）
    page_origin: dict              # （回写，阶段三）
    native_nodes: dict             # local：原生页节点
    scan_indexes: list             # local：扫描页清单（主体分类产出）
    cloud_pages: dict              # {page_index: [Block]}（云端/自定义填充）
    coordinate_check: dict         # （回写）
    ocr_config: Any                # load_ocr_config() 结果（local）
    cfg: dict                      # 引擎可回写（local 写 ocr_engine）
    cancel_callback: Callable
    consent_callback: Callable
    # adapter 回写（parse_pdf 后续阶段消费）
    cloud_client_used: Any = None
    ocr_result: Any = None
    ocr_note: str | None = None
    document_error: str | None = None
    batch_id: str | None = None


@dataclass
class EngineSpec:
    """一个解析引擎的注册信息（标识/显示名/配置字段/能力/调用入口）。"""

    engine_id: str
    display_name: str
    config_fields: dict            # {字段: {"label","default","secret"}}
    capability: str                # "text+coords" | "text_page_only" | "mixed"
    matches: Callable              # (run_engine, request_engine) -> bool
    run: Callable | None = None    # run(ctx)；自定义引擎由 registry 包装
    custom: bool = False           # 用户自定义实例


_REGISTRY: dict[str, EngineSpec] = {}


def register_engine(spec: EngineSpec) -> None:
    _REGISTRY[spec.engine_id] = spec


# 内置三引擎注册（run 入口保留在 parse_pdf 内已验证分支中；不破坏现有逻辑）
register_engine(EngineSpec(
    engine_id="local", display_name="本地 OCR（离线）",
    config_fields={}, capability="text",
    matches=lambda run_engine, request_engine: request_engine == "local",
))
register_engine(EngineSpec(
    engine_id="deepseek", display_name="DeepSeek-OCR 云端",
    config_fields={
        "api_base": {"label": "服务地址",
                     "default": "https://api.siliconflow.cn/v1"},
        "model_id": {"label": "模型标识",
                     "default": "deepseek-ai/DeepSeek-OCR"},
        "api_key": {"label": "API Key", "secret": True},
    },
    capability="text+coords",
    matches=lambda run_engine, request_engine: request_engine == "deepseek",
))
register_engine(EngineSpec(
    engine_id="mineru", display_name="MinerU 云端",
    config_fields={
        "api_base": {"label": "服务地址",
                     "default": "https://mineru.net/api/v4"},
        "model_version": {"label": "模型版本", "default": ""},
        "token": {"label": "API Token", "secret": True},
        "enable_table": {"label": "启用表格识别", "default": True},
    },
    capability="text+coords",
    matches=lambda run_engine, request_engine: request_engine == "mineru",
))


def built_in_engine_ids() -> tuple[str, ...]:
    return tuple(spec.engine_id for spec in _REGISTRY.values() if not spec.custom)


def all_engines() -> list[EngineSpec]:
    """全部引擎（内置 + 用户自定义实例，自定义动态读取配置中心）。"""
    engines = [spec for spec in _REGISTRY.values() if not spec.custom]
    try:
        engines.extend(_custom_engine_specs())
    except Exception:
        pass  # 数据目录未就绪时跳过自定义引擎（不影响内置引擎）
    return engines


def resolve_engine(engine_id: str) -> EngineSpec | None:
    """按 engine_id 解析引擎；自定义实例动态包装（model_config 读取）。"""
    spec = _REGISTRY.get(engine_id)
    if spec is not None:
        return spec
    if engine_id.startswith(CUSTOM_ENGINE_PREFIX):
        return _custom_spec(engine_id)
    return None


def _custom_engine_specs() -> list[EngineSpec]:
    """用户自定义引擎实例 → EngineSpec 列表（all_engines/错误消息用）。"""
    from ocr_agent import model_config
    from ocr_agent.parsing.custom_ocr import run_custom_vision_stage

    specs: list[EngineSpec] = []
    for instance in model_config.list_custom_parse_engines():
        eid = instance.get("id") or ""
        specs.append(EngineSpec(
            engine_id=eid,
            display_name=instance.get("display_name") or eid,
            config_fields={
                "display_name": {"label": "引擎名称"},
                "api_base": {"label": "服务地址"},
                "model_id": {"label": "模型 ID"},
                "api_key": {"label": "API Key", "secret": True},
                "prompt": {"label": "转换提示词"},
            },
            capability="text_page_only",
            matches=lambda run_engine, request_engine, _eid=eid: run_engine == _eid,
            run=lambda ctx, inst=instance: run_custom_vision_stage(ctx, inst),
            custom=True,
        ))
    return specs


def _custom_spec(engine_id: str) -> EngineSpec | None:
    """把用户自定义引擎实例包装为 EngineSpec（run 委托视觉适配器）。"""
    from ocr_agent import model_config
    from ocr_agent.parsing.custom_ocr import run_custom_vision_stage

    instance = model_config.get_custom_parse_engine(engine_id)
    if instance is None:
        return None
    return EngineSpec(
        engine_id=engine_id,
        display_name=instance.get("display_name") or engine_id,
        config_fields={
            "display_name": {"label": "引擎名称"},
            "api_base": {"label": "服务地址（OpenAI 兼容，含 /v1）"},
            "model_id": {"label": "模型 ID"},
            "api_key": {"label": "API Key", "secret": True},
            "prompt": {"label": "转换提示词"},
        },
        capability="text_page_only",
        matches=lambda run_engine, request_engine: run_engine == engine_id,
        run=lambda ctx: run_custom_vision_stage(ctx, instance),
        custom=True,
    )


# ------------------------------------------------- 自定义引擎的配置中心接口


def list_custom_engines() -> list[dict]:
    from ocr_agent import model_config

    return model_config.list_custom_parse_engines()


def add_custom_engine(*, display_name: str, api_base: str, model_id: str,
                      api_key: str = "", prompt: str = "") -> dict:
    """添加自定义视觉引擎实例并注册；返回实例（含生成的 engine_id）。"""
    from ocr_agent import model_config
    from ocr_agent.parsing.custom_ocr import DEFAULT_VISION_PROMPT

    instance = model_config.add_custom_parse_engine(
        display_name=display_name, api_base=api_base, model_id=model_id,
        api_key=api_key,
        prompt=prompt.strip() or DEFAULT_VISION_PROMPT)
    return instance


def update_custom_engine(engine_id: str, *, display_name: str = "",
                         api_base: str = "", model_id: str = "",
                         api_key: str = "", prompt: str = "") -> dict | None:
    """更新自定义引擎实例；Key 留空沿用已存凭据。返回更新后的实例。"""
    from ocr_agent import model_config

    return model_config.update_custom_parse_engine(
        engine_id, display_name=display_name, api_base=api_base,
        model_id=model_id, api_key=api_key, prompt=prompt)


def delete_custom_engine(engine_id: str) -> bool:
    """删除自定义引擎实例并正确清理其凭据引用。"""
    from ocr_agent import model_config

    return model_config.delete_custom_parse_engine(engine_id)


def engine_matches(run_engine: str, request_engine: str) -> bool:
    """引擎归属匹配（API 防重复守卫）：内置走 spec.matches，
    自定义引擎 run 记录 = request_engine（一一对应）。"""
    spec = _REGISTRY.get(request_engine)
    if spec is not None:
        return bool(spec.matches(run_engine, request_engine))
    if request_engine.startswith(CUSTOM_ENGINE_PREFIX):
        return run_engine == request_engine
    return False


def run_stage(ctx: Any) -> None:
    """识别阶段统一分发入口（parse_pdf 调用）。"""
    spec = resolve_engine(ctx.engine)
    if spec is None:
        from ocr_agent.parsing.ocr_registry import all_engines

        raise ModelConfigError(
            "INVALID_ENGINE",
            f"未知解析引擎: {ctx.engine!r}（可用: "
            f"{[s.engine_id for s in all_engines()]}）")
    spec.run(ctx)
