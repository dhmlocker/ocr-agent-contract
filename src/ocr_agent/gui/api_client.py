"""GUI 侧 API 客户端、后台轮询线程与后台动作执行器。

界面线程不做任何网络/IO：轮询（每秒 health + 任务 + 文档列表）和一次性
动作（导入 / 创建任务 / 取消）都在 Python 线程里执行，通过 Qt 信号回传。
"""

from __future__ import annotations

import threading
import uuid
from pathlib import Path
from typing import Any, Callable

import httpx
from PySide6.QtCore import QObject, Signal

TOKEN_HEADER = "X-Access-Token"


class ApiError(RuntimeError):
    """API 返回错误（保留稳定错误码与可读消息）。"""

    def __init__(self, code: str, message: str, status: int | None = None) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.status = status


class ApiClient:
    """同步 HTTP 客户端（只在非界面线程中使用）。"""

    def __init__(self, base_url: str, token: str, timeout: float = 3.0) -> None:
        self._client = httpx.Client(
            base_url=base_url,
            timeout=timeout,
            headers={TOKEN_HEADER: token},
            trust_env=False,  # 本机 127.0.0.1 直连：绝不读取 HTTP(S)_PROXY 等环境代理，防止请求与令牌外发
        )

    def close(self) -> None:
        self._client.close()

    def _request(self, method: str, path: str, **kwargs: Any) -> dict:
        response = self._client.request(method, path, **kwargs)
        if response.status_code >= 400:
            try:
                detail = response.json().get("error", {})
            except Exception:
                detail = {}
            raise ApiError(
                detail.get("code", f"HTTP_{response.status_code}"),
                detail.get("message", response.text[:200]),
                response.status_code,
            )
        return response.json()

    def health(self) -> dict:
        # /health 无敏感信息、无需令牌；直接 GET，便于探活
        response = self._client.get("/health")
        response.raise_for_status()
        return response.json()

    def list_documents(self) -> dict:
        return self._request("GET", "/documents")

    def get_document(self, doc_id: str) -> dict:
        return self._request("GET", f"/documents/{doc_id}")

    def get_parse_result(self, doc_id: str) -> dict:
        """该文档当前可用的解析结果（打开文档时自动加载）。"""
        return self._request("GET", f"/documents/{doc_id}/parse-result")

    def import_document(self, path: Path) -> dict:
        data = path.read_bytes()
        return self._request(
            "POST", "/documents",
            files={"file": (path.name, data, "application/pdf")},
        )

    def list_tasks(self) -> dict:
        return self._request("GET", "/tasks")

    def get_task(self, task_id: str) -> dict:
        return self._request("GET", f"/tasks/{task_id}")

    def create_task(self, document_ids: list[str], idempotency_key: str | None = None,
                    task_type: str = "mock", params: dict | None = None) -> dict:
        body: dict[str, Any] = {
            "type": task_type,
            "document_ids": document_ids,
            "idempotency_key": idempotency_key or uuid.uuid4().hex,
        }
        if params is not None:
            body["params"] = params
        return self._request("POST", "/tasks", json=body)

    def cancel_task(self, task_id: str) -> dict:
        return self._request("POST", f"/tasks/{task_id}/cancel")

    def search_document(self, doc_id: str, query: str,
                        run_id: str = "") -> dict:
        params: dict[str, Any] = {"q": query}
        if run_id:
            params["run_id"] = run_id
        return self._request("GET", f"/documents/{doc_id}/search",
                             params=params)

    def get_findings(self, doc_id: str) -> dict:
        return self._request("GET", f"/documents/{doc_id}/findings")

    def add_review(self, finding_id: str, action: str, *,
                   original_value: str | None = None,
                   corrected_value: str | None = None,
                   note: str = "") -> dict:
        body: dict[str, Any] = {"finding_id": finding_id, "action": action}
        if original_value:
            body["original_value"] = original_value
        if corrected_value:
            body["corrected_value"] = corrected_value
        if note:
            body["note"] = note
        return self._request("POST", "/reviews", json=body)

    def export_analysis(self, doc_id: str, format: str = "json") -> dict:
        return self._request("GET", f"/documents/{doc_id}/export",
                             params={"format": format})

    def shutdown(self) -> None:
        """尽力而为的优雅关闭（失败由调用方兜底强杀）。"""
        try:
            self._request("POST", "/shutdown")
        except Exception:
            pass


class HealthTaskPoller(QObject):
    """每秒轮询一次健康状态 / 任务列表 / 文档列表（后台线程）。"""

    health_updated = Signal(dict)
    tasks_updated = Signal(list)
    documents_updated = Signal(list)
    poll_error = Signal(str)  # 空串表示恢复正常

    def __init__(self, client: ApiClient, interval_s: float = 1.0,
                 parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._client = client
        self._interval = interval_s
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="api-poller", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    def _safe_emit(self, signal, *args) -> None:
        """关闭阶段接收对象可能已销毁；信号发送失败静默忽略。"""
        try:
            signal.emit(*args)
        except RuntimeError:
            pass

    def _loop(self) -> None:
        while not self._stop_event.wait(self._interval):
            try:
                self._safe_emit(self.health_updated, self._client.health())
                self._safe_emit(self.tasks_updated,
                                self._client.list_tasks().get("tasks", []))
                self._safe_emit(self.documents_updated,
                                self._client.list_documents().get("documents", []))
                self._safe_emit(self.poll_error, "")
            except Exception as exc:
                # 通信失败时同步给出"离线"健康快照，界面就绪状态立即变红
                self._safe_emit(self.health_updated, {
                    "api": {"ready": False, "version": None,
                            "error": type(exc).__name__},
                    "worker": {"ready": False},
                })
                self._safe_emit(self.poll_error, f"{type(exc).__name__}: {exc}")


class ActionRunner(QObject):
    """把一次性 API 动作放到后台线程执行，完成后以信号回传。"""

    finished = Signal(str, object)  # (动作名, 结果)
    failed = Signal(str, str)       # (动作名, 错误消息)

    def _safe_emit(self, signal, *args) -> None:
        """关闭阶段接收对象可能已销毁；信号发送失败静默忽略。"""
        try:
            signal.emit(*args)
        except RuntimeError:
            pass

    def run(self, name: str, fn: Callable[[], Any]) -> None:
        def target() -> None:
            try:
                self._safe_emit(self.finished, name, fn())
            except Exception as exc:
                code = getattr(exc, "code", type(exc).__name__)
                message = getattr(exc, "message", str(exc))
                self._safe_emit(self.failed, name, f"{code}: {message}")

        threading.Thread(target=target, name=f"action-{name}", daemon=True).start()
