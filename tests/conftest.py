"""阶段 1 e2e 公共夹具：真实子进程 API / Worker（不是 mock 返回）。"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterator

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "tests" / "fixtures"
NATIVE_PDF = FIXTURES / "synthetic_contract_native.pdf"
SCANNED_PDF = FIXTURES / "synthetic_contract_scanned.pdf"


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture()
def data_env(tmp_path, monkeypatch):
    """独立数据目录 + 已初始化数据库（OCR 默认关闭，测试按需覆盖）。"""
    from ocr_agent import config, db

    data_dir = tmp_path / "data"
    monkeypatch.setenv("OCR_AGENT_DATA_DIR", str(data_dir))
    monkeypatch.setenv("OCR_AGENT_OCR_ENGINE", "none")
    db.init_db(config.db_path())
    return data_dir


@pytest.fixture()
def isolated_config_dir(data_env):
    """独立数据目录（data_env）+ 清空机器级全局凭据。

    Windows 凭据管理器是机器级全局存储，模型配置相关测试间必须隔离密钥状态。
    """
    from ocr_agent import model_config

    secret_targets = ["llm", "agent", "analysis"]
    for engine in model_config.PARSE_ENGINES:
        for field_name, rule in model_config.PARSE_ENGINE_FIELDS[engine].items():
            if rule.get("secret"):
                secret_targets.append(f"parse_{engine}_{field_name}")
    for target in secret_targets:
        model_config._store_secret(target, "")
    yield data_env
    for target in secret_targets:
        model_config._store_secret(target, "")


class Cluster:
    """一组真实子进程：API（必启）+ Worker（按需），共享同一临时数据目录。"""

    def __init__(self, tmp_path: Path) -> None:
        self.data_dir = tmp_path / "data"
        self.port = pick_free_port()
        self.token = f"test-{os.urandom(12).hex()}"
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.api_proc: subprocess.Popen | None = None
        self.worker_procs: list[subprocess.Popen] = []
        self._log_dir = tmp_path / "proc_logs"
        self._log_dir.mkdir(parents=True, exist_ok=True)
        self.start_api()

    def _env(self, *, with_token: bool) -> dict:
        env = dict(os.environ)
        env["OCR_AGENT_DATA_DIR"] = str(self.data_dir)
        env["OCR_AGENT_PARENT_PID"] = str(os.getpid())
        env["PYTHONIOENCODING"] = "utf-8"
        if with_token:
            env["OCR_AGENT_API_PORT"] = str(self.port)
            env["OCR_AGENT_API_TOKEN"] = self.token
        return env

    def _spawn(self, module: str, env: dict, log_name: str) -> subprocess.Popen:
        log = open(self._log_dir / log_name, "wb")
        return subprocess.Popen(
            [sys.executable, "-m", module],
            env=env,
            cwd=str(REPO_ROOT),
            stdout=log,
            stderr=subprocess.STDOUT,
        )

    def start_api(self) -> subprocess.Popen:
        self.api_proc = self._spawn("ocr_agent.api", self._env(with_token=True), "api.log")
        return self.api_proc

    def start_worker(self, env_extra: dict | None = None) -> subprocess.Popen:
        env = self._env(with_token=False)
        env.update(env_extra or {})
        proc = self._spawn("ocr_agent.worker", env, f"worker-{len(self.worker_procs)}.log")
        self.worker_procs.append(proc)
        return proc

    def client(self, timeout: float = 5.0) -> httpx.Client:
        return httpx.Client(
            base_url=self.base_url, timeout=timeout,
            headers={"X-Access-Token": self.token},
            trust_env=False,  # 本机直连，不经过系统代理
        )

    def wait_api_ready(self, timeout_s: float = 20.0) -> dict:
        deadline = time.monotonic() + timeout_s
        last_error = ""
        with httpx.Client(base_url=self.base_url, timeout=2.0, trust_env=False) as client:
            while time.monotonic() < deadline:
                if self.api_proc and self.api_proc.poll() is not None:
                    raise RuntimeError(f"API 进程提前退出（日志: {self._log_dir / 'api.log'}）")
                try:
                    response = client.get("/health")
                    if response.status_code == 200:
                        return response.json()
                    last_error = f"HTTP {response.status_code}"
                except Exception as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                time.sleep(0.2)
        raise RuntimeError(f"API 未就绪: {last_error}")

    def wait_worker_ready(self, client: httpx.Client, timeout_s: float = 15.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            payload = client.get("/health").json()
            if payload.get("worker", {}).get("ready"):
                return
            time.sleep(0.2)
        raise RuntimeError("Worker 心跳超时未就绪")

    def wait_worker_gone(self, client: httpx.Client, timeout_s: float = 10.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            payload = client.get("/health").json()
            if not payload.get("worker", {}).get("ready"):
                return
            time.sleep(0.2)
        raise RuntimeError("Worker 心跳未过期（/health 仍显示就绪）")

    def stop_worker(self, proc: subprocess.Popen) -> None:
        if proc.poll() is None:
            proc.terminate()  # Windows：立即终止
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    def stop_api(self) -> None:
        proc = self.api_proc
        if proc and proc.poll() is None:
            try:
                with self.client(timeout=2.0) as client:
                    client.post("/shutdown")
                proc.wait(timeout=6)
                return
            except Exception:
                pass
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()

    def shutdown(self) -> None:
        self.stop_api()
        for proc in self.worker_procs:
            self.stop_worker(proc)


@pytest.fixture()
def cluster(tmp_path: Path) -> Iterator[Cluster]:
    cluster = Cluster(tmp_path)
    try:
        cluster.wait_api_ready()
        yield cluster
    finally:
        cluster.shutdown()


@pytest.fixture()
def worker(cluster: Cluster) -> subprocess.Popen:
    proc = cluster.start_worker()
    cluster.wait_worker_ready(cluster.client(), timeout_s=15)
    return proc


@pytest.fixture()
def api(cluster: Cluster) -> Iterator[httpx.Client]:
    client = cluster.client()
    try:
        yield client
    finally:
        client.close()


def wait_task_status(
    client: httpx.Client,
    task_id: str,
    statuses: set[str],
    timeout_s: float = 30.0,
) -> tuple[dict, list]:
    """轮询直到任务进入目标状态集合；返回 (最终任务, 全部观测记录)。"""
    observations: list[tuple[str, float]] = []
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        response = client.get(f"/tasks/{task_id}")
        try:
            task = response.json()
        except Exception as exc:
            raise RuntimeError(
                f"任务轮询收到非 JSON 响应: HTTP {response.status_code} "
                f"{response.text[:200]!r}（原异常 {exc}）"
            )
        if response.status_code != 200 or "status" not in task or "progress" not in task:
            raise RuntimeError(
                f"任务轮询响应异常: HTTP {response.status_code} {response.text[:300]!r}"
            )
        observations.append((task["status"], task["progress"]))
        if task["status"] in statuses:
            return task, observations
        time.sleep(0.15)
    raise TimeoutError(
        f"任务 {task_id} 未在 {timeout_s}s 内进入 {statuses}；末尾观测 {observations[-8:]}"
    )
