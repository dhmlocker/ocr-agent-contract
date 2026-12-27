"""进程级配置：路径、令牌、端口均由启动方（GUI / 测试 / 演示脚本）经环境变量传入。

安全约定：
- 访问令牌只经环境变量 ``OCR_AGENT_API_TOKEN`` 传给 API 进程，
  不写入仓库、日志或固定配置文件；
- 数据目录默认在用户本机可写目录（%LOCALAPPDATA%\\ocr-agent-contract），
  不落在 Git 跟踪目录内；测试经 ``OCR_AGENT_DATA_DIR`` 覆盖到临时目录。
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

APP_NAME = "ocr-agent-contract"
API_VERSION = "0.1.0"

# 心跳与轮询节奏（秒）
HEARTBEAT_INTERVAL_S = 2.0
HEARTBEAT_STALE_S = 6.0
WORKER_POLL_INTERVAL_S = 0.2

# 阶段 1 模拟任务的节奏
MOCK_TASK_STEPS = 10
MOCK_TASK_STEP_INTERVAL_S = 0.35


def data_dir() -> Path:
    """数据目录（任务包 8 T8-01：开发/交付环境隔离）。

    - OCR_AGENT_DATA_DIR 环境变量优先（测试/自动化验证用）；
    - 打包交付版（PyInstaller frozen）使用独立目录 `OCR_Agent`：
      首次启动为干净的空列表，不混入开发测试历史；
    - 开发环境保持 `ocr-agent-contract`，已有数据不受影响。
    """
    override = os.environ.get("OCR_AGENT_DATA_DIR", "").strip()
    if override:
        return Path(override)
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    import sys as _sys

    if getattr(_sys, "frozen", False):
        return Path(base) / "OCR_Agent"
    return Path(base) / APP_NAME


def db_path() -> Path:
    return data_dir() / "ocr.db"


def documents_dir() -> Path:
    return data_dir() / "documents"


def logs_dir() -> Path:
    return data_dir() / "logs"


def worker_stop_file() -> Path:
    """Worker 的协作式停止信号文件（由 GUI 在关闭阶段写入）。"""
    return data_dir() / "worker.stop"


def api_token() -> str | None:
    value = os.environ.get("OCR_AGENT_API_TOKEN", "").strip()
    return value or None


def api_port() -> int:
    return int(os.environ.get("OCR_AGENT_API_PORT", "8765"))


def parent_pid() -> int | None:
    value = os.environ.get("OCR_AGENT_PARENT_PID", "").strip()
    return int(value) if value.isdigit() else None


def parent_process_alive(pid: int) -> bool:
    """Windows 看门狗：父进程是否仍存活（防 GUI 崩溃后遗留孤儿进程）。"""
    if sys.platform != "win32":
        return True
    SYNCHRONIZE = 0x00100000
    WAIT_OBJECT_0 = 0x00000000
    WAIT_TIMEOUT = 0x00000102
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(SYNCHRONIZE, False, pid)
    if not handle:  # 打不开（已退出或无权限）视为不存活
        return False
    try:
        return kernel32.WaitForSingleObject(handle, 0) == WAIT_TIMEOUT
    finally:
        kernel32.CloseHandle(handle)


# ---------------------------------------------------------------------------
# 阶段 4：Agent（LLM 决策层 + 工具调用预算）

LLM_BASE_URL_DEFAULT = "https://maas-api.cn-huabei-1.xf-yun.com/v2"
LLM_MODEL_DEFAULT = "spark-x2.6"


def _provider_for(base_url: str) -> str:
    """由 base_url 推导服务商标识（授权展示与校验共用，不写死单一供应商）。"""
    host = base_url.split("//", 1)[-1].split("/", 1)[0].lower()
    if "11434" in host or "ollama" in host:
        return "Ollama（本机/远程）"
    if "siliconflow" in host:
        return "硅基流动 SiliconFlow"
    if "xf-yun" in host or "xfyun" in host:
        return "讯飞星辰 Spark（讯飞开放平台）"
    return f"OpenAI 兼容服务 {host}"


def _saved_model_config(purpose: str) -> dict | None:
    """模型配置中心的持久化配置；读取失败时返回 None（回退默认）。

    任务包 8：analysis 与 agent 统一使用 "llm"（智能理解模型）配置。
    本函数不读取任何密钥（凭据仅在 LLM 客户端构造时进入内存）。
    """
    try:
        from ocr_agent import model_config

        saved = model_config.load_config().get(purpose)
    except Exception:
        return None
    if not saved:
        return None
    try:
        from ocr_agent.model_config import effective_config

        return effective_config(purpose)
    except Exception:
        return None


def agent_llm_base_url() -> str:
    saved = _saved_model_config("llm")
    if saved:
        return saved["chat_base_url"]
    return os.environ.get("OCR_AGENT_LLM_BASE_URL",
                          LLM_BASE_URL_DEFAULT).strip().rstrip("/")


def agent_llm_provider() -> str:
    """Agent 决策层语言模型的服务商标识（授权展示与校验共用，由 base_url 推导）。"""
    return _provider_for(agent_llm_base_url())


def agent_llm_model() -> str:
    saved = _saved_model_config("llm")
    if saved:
        return saved["model"]
    return os.environ.get("OCR_AGENT_LLM_MODEL", LLM_MODEL_DEFAULT).strip()


# ---------------------------------------------------------------------------
# 任务包3：合同分析语义抽取使用的模型（默认与 Agent 共用服务商/模型，
# 可用 OCR_AGENT_ANALYSIS_LLM_* 单独覆盖，例如临时切换到其他兼容服务）

def analysis_llm_base_url() -> str:
    saved = _saved_model_config("llm")
    if saved:
        return saved["chat_base_url"]
    return os.environ.get("OCR_AGENT_ANALYSIS_LLM_BASE_URL",
                          agent_llm_base_url()).strip().rstrip("/")


def analysis_llm_model() -> str:
    saved = _saved_model_config("llm")
    if saved:
        return saved["model"]
    return os.environ.get("OCR_AGENT_ANALYSIS_LLM_MODEL",
                          agent_llm_model()).strip()


def analysis_llm_provider() -> str:
    return _provider_for(analysis_llm_base_url())


def analysis_llm_timeout_s() -> float:
    """分析调用超时：推理型模型（如 spark-x2.6）单个主题可能需要更长时间。"""
    return float(os.environ.get("OCR_AGENT_ANALYSIS_LLM_TIMEOUT_S", "120"))


def analysis_llm_max_tokens() -> int:
    """单次输出上限：结构化 JSON 足够，避免长推理把时间/费用拖高。"""
    return int(os.environ.get("OCR_AGENT_ANALYSIS_LLM_MAX_TOKENS", "8192"))


def agent_max_rounds() -> int:
    return int(os.environ.get("OCR_AGENT_AGENT_MAX_ROUNDS", "10"))


def agent_budget_s() -> float:
    return float(os.environ.get("OCR_AGENT_AGENT_BUDGET_S", "240"))


def agent_llm_timeout_s() -> float:
    return float(os.environ.get("OCR_AGENT_LLM_TIMEOUT_S", "60"))
