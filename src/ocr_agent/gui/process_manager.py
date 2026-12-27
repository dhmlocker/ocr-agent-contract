"""进程管理：GUI 通过 QProcess 启停 API 与 Worker（三进程架构）。

- 每次启动生成随机访问令牌与空闲端口；令牌只通过环境变量传给 API 进程，
  不写入磁盘、日志或仓库；
- 关闭阶段：先协作式停止（Worker 停止信号文件 + API /shutdown），再有限等待，
  最后可控强杀，不留下孤儿进程。
"""

from __future__ import annotations

import os
import secrets
import socket
import sys
import os
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal

from ocr_agent import config

import sys as _sys_mod

if getattr(_sys_mod, "frozen", False):  # 打包后无仓库目录，用 exe 所在目录
    REPO_ROOT = Path(_sys_mod.executable).resolve().parent
else:
    REPO_ROOT = Path(__file__).resolve().parents[3]


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class ProcessManager(QObject):
    process_finished = Signal(str, int, str)   # (name, exit_code, exit_status)
    process_error = Signal(str, str)           # (name, error描述)

    def __init__(
        self,
        *,
        data_dir: Path | None = None,
        port: int | None = None,
        token: str | None = None,
        start_api: bool = True,
        start_worker: bool = True,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.data_dir = Path(data_dir) if data_dir else config.data_dir()
        # 任务包7：允许经环境变量固定端口/令牌（打包版自动化验证用；
        # 未设置时行为不变——随机端口 + 随机令牌，不落盘）
        try:
            env_port = int(os.environ.get("OCR_AGENT_API_PORT", "0") or 0)
        except (TypeError, ValueError):
            env_port = 0
        env_token = os.environ.get("OCR_AGENT_API_TOKEN", "").strip()
        self.port = port or (env_port or pick_free_port())
        self.token = token or (env_token or secrets.token_urlsafe(32))
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._start_api = start_api
        self._start_worker = start_worker
        self.api_process: QProcess | None = None
        self.worker_process: QProcess | None = None

    def _base_env(self) -> QProcessEnvironment:
        env = QProcessEnvironment.systemEnvironment()
        env.insert("OCR_AGENT_DATA_DIR", str(self.data_dir))
        env.insert("OCR_AGENT_PARENT_PID", str(os.getpid()))
        return env

    @staticmethod
    def _child_command(mode: str) -> tuple[str, list[str]]:
        """子进程启动命令：开发=python -m；打包( frozen)=主exe --子命令。"""
        import sys as _sys

        if getattr(_sys, "frozen", False):  # PyInstaller onedir/onefile
            flag = "--serve-api" if mode == "api" else "--run-worker"
            return _sys.executable, [flag]
        module = "ocr_agent.api" if mode == "api" else "ocr_agent.worker"
        return _sys.executable, ["-m", module]

    def start(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        logs_dir = self.data_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)

        if self._start_api:
            env = self._base_env()
            env.insert("OCR_AGENT_API_PORT", str(self.port))
            env.insert("OCR_AGENT_API_TOKEN", self.token)  # 仅进入 API 子进程环境
            proc = QProcess(self)
            proc.setProcessChannelMode(QProcess.ProcessChannelMode.SeparateChannels)
            proc.setProcessEnvironment(env)
            proc.setWorkingDirectory(str(REPO_ROOT))
            proc.setStandardOutputFile(str(logs_dir / "api.log"))
            proc.setStandardErrorFile(str(logs_dir / "api.err.log"))
            proc.finished.connect(
                lambda code, status, name="api": self._emit_process_finished(name, int(code), str(status))
            )
            proc.errorOccurred.connect(
                lambda error, name="api": self._emit_process_error(name, str(error))
            )
            program, args = self._child_command("api")
            proc.start(program, args)
            self.api_process = proc

        if self._start_worker:
            proc = QProcess(self)
            proc.setProcessChannelMode(QProcess.ProcessChannelMode.SeparateChannels)
            proc.setProcessEnvironment(self._base_env())
            proc.setWorkingDirectory(str(REPO_ROOT))
            proc.setStandardOutputFile(str(logs_dir / "worker.log"))
            proc.setStandardErrorFile(str(logs_dir / "worker.err.log"))
            proc.finished.connect(
                lambda code, status, name="worker": self._emit_process_finished(name, int(code), str(status))
            )
            proc.errorOccurred.connect(
                lambda error, name="worker": self._emit_process_error(name, str(error))
            )
            program, args = self._child_command("worker")
            proc.start(program, args)
            self.worker_process = proc

    def _emit_process_finished(self, name: str, code: int, status: str) -> None:
        try:
            self.process_finished.emit(name, int(code), str(status))
        except RuntimeError:
            pass  # 应用拆除阶段接收对象已销毁，忽略

    def _emit_process_error(self, name: str, error: str) -> None:
        try:
            self.process_error.emit(name, str(error))
        except RuntimeError:
            pass  # 应用拆除阶段接收对象已销毁，忽略

    def stop(self, *, timeout_ms: int = 3000) -> None:
        """关闭顺序：协作式停止 → 有限等待 → 可控终止（terminate/kill 兜底）。

        停止信号写入本管理器持有的数据目录（与 Worker 侧经
        OCR_AGENT_DATA_DIR 看到的路径一致），而不是 GUI 自身进程环境
        推导出的默认目录——自定义数据目录下二者曾经不一致。
        """
        stop_file = self.data_dir / "worker.stop"
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            stop_file.write_text("stop", encoding="utf-8")
        except OSError:
            pass
        try:
            from ocr_agent.gui.api_client import ApiClient

            ApiClient(self.base_url, self.token, timeout=2.0).shutdown()
        except Exception:
            pass

        for proc in (self.worker_process, self.api_process):
            if proc is None or proc.state() == QProcess.ProcessState.NotRunning:
                continue
            if not proc.waitForFinished(timeout_ms):
                proc.terminate()
                if not proc.waitForFinished(2000):
                    proc.kill()
                    proc.waitForFinished(1000)
        try:
            stop_file.unlink(missing_ok=True)
        except OSError:
            pass

    def all_stopped(self) -> bool:
        for proc in (self.api_process, self.worker_process):
            if proc is not None and proc.state() != QProcess.ProcessState.NotRunning:
                return False
        return True
