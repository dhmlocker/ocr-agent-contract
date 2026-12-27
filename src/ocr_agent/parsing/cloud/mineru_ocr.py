"""MinerU 云端客户端（官方 V4 批量解析 API），复用旧项目已验证流程。

复用自旧项目（只读参考，重写为新工程契约）：
- ``adapters/mineru.py``：4 步流程（申请上传链接 → PUT 上传（**不带 Content-Type**）
  → 轮询 extract-results/batch/{batch_id} → full_zip_url 下载）；
- 下载用标准库 http.client + User-Agent（该 CDN 对 httpx TLS 握手直接断开，
  旧项目实测结论）；解压增加**路径穿越/符号链接/总体积**安全防护；
- ``normalize/mineru.py``：content_list 语义（text_level 表标题、table_body 为
  HTML、equation 保留 LaTeX、image/chart 仅保留 caption）。

行为约定：
- 整本 PDF 一次上传；token 解析：环境变量优先、Windows 凭据管理器兜底
  （OcrAgent:mineru_api_token，值不打印不落盘）；
- 轮询每圈调用 ``cancel_check``（任务取消 → 立即中止，保留 batch_id）；
- 轮询超时**不重新提交**：错误携带 batch_id，并把 batch_id 写入状态文件；
  后续解析优先按 batch_id 查询已有任务；
- 结果 zip 解压防路径穿越；原始 zip 与解压产物保存为原始解析产物；
- 测试钩子 ``OCR_AGENT_MINERU_MOCK_RESPONSE``（JSON 文件，content_list）：
  设置后不发网络请求，直接返回文件内容。
"""

from __future__ import annotations

import json
import os
import time
import zipfile
from pathlib import Path

import httpx

API_BASE_DEFAULT = "https://mineru.net/api/v4"
MODEL_VERSION_DEFAULT = "vlm"
CREDENTIAL_TARGET = "OcrAgent:mineru_api_token"
_DONE_STATES = {"done"}
_FAIL_STATES = {"failed"}
_ZIP_TOTAL_SIZE_CAP = 512 * 1024 * 1024
_MOCK_ENV = "OCR_AGENT_MINERU_MOCK_RESPONSE"


class MineruError(RuntimeError):
    """MinerU 流程的稳定错误。batch_id 存在时携带（供超时后查询）。"""

    def __init__(self, code: str, message: str, batch_id: str | None = None) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.batch_id = batch_id


def resolve_mineru_token() -> str:
    from ocr_agent import model_config

    configured = model_config.parse_engine_field("mineru", "token")
    if configured:
        return configured
    for name in ("OCR_AGENT_MINERU_API_TOKEN", "MINERU_API_TOKEN"):
        value = (os.environ.get(name) or "").strip()
        if value:
            return value
    if os.name == "nt":
        return (_cred_read(CREDENTIAL_TARGET) or "").strip()
    return ""


def _cred_read(target: str) -> str | None:
    if os.name != "nt":
        return None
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

    advapi32 = ctypes.windll.advapi32
    credential = CREDENTIAL()
    if not advapi32.CredReadW(target, 1, 0, ctypes.byref(credential)):
        return None
    try:
        size = credential.CredentialBlobSize
        blob = ctypes.string_at(credential.CredentialBlob, size) if size else b""
        return blob.decode("utf-16-le", errors="replace")
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(credential.CredentialBlob))


def _mock_response() -> dict | None:
    path = os.environ.get(_MOCK_ENV, "").strip()
    if not path:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def content_list_to_pages(content_list: list, requested: list[int],
                          *, layout_summary: dict | None = None
                          ) -> dict[str, list[dict]]:
    """MinerU content_list → {str(page_idx): [块]}（0 起页）。

    每块：{"type","text","table","structure","notes","bbox","merge_prev"}。

    - text 块带 ``text_level`` → title，否则 paragraph；
    - ``aside_text``（页眉/页脚/页码）作为 other 保留，不静默丢弃；
    - table 块 ``table_body``（HTML）→ 结构化；行列不一致时保留可信文字并
      标记 partial（``build_table_from_html``）；表格标题/脚注同页保留；
    - equation 保留 LaTeX 文本；image/chart 保留 caption / footnote / content；
    - ``bbox`` 原样保留（0–1000 网格待核实，本函数不做单位假设）；
    - ``merge_prev`` 来自 layout 的跨页续接标记（仅作提示，由上层结合
      文字连续性判断后才合并）。
    """
    from ocr_agent.parsing.cloud.deepseek_ocr import build_table_from_html

    requested_set = set(requested)
    pages: dict[str, list[dict]] = {}
    for item in content_list:
        if not isinstance(item, dict):
            continue
        page_idx = item.get("page_idx")
        if not isinstance(page_idx, int) or page_idx < 0 or page_idx not in requested_set:
            continue
        item_type = item.get("type")
        blocks = pages.setdefault(str(page_idx), [])
        bbox = item.get("bbox") if isinstance(item.get("bbox"), list) else None
        if item_type == "table":
            for caption in item.get("table_caption") or []:
                if isinstance(caption, str) and caption.strip():
                    blocks.append(_block("paragraph", caption, bbox))
            built = build_table_from_html(item.get("table_body") or "")
            blocks.append({"type": "table", "text": built["text"],
                           "table": built["table"], "structure": built["structure"],
                           "notes": built["notes"], "bbox": bbox,
                           "merge_prev": False})
            for footnote in item.get("table_footnote") or []:
                if isinstance(footnote, str) and footnote.strip():
                    blocks.append(_block("paragraph", footnote, bbox))
            continue
        if item_type == "equation":
            latex = item.get("text")
            if isinstance(latex, str) and latex.strip():
                blocks.append(_block("paragraph", latex, bbox))
            continue
        if item_type in ("image", "chart"):
            for key in ("img_caption", "chart_caption",
                        "image_caption", "img_footnote", "image_footnote"):
                for caption in item.get(key) or []:
                    if isinstance(caption, str) and caption.strip():
                        blocks.append(_block("paragraph", caption, bbox))
            content = item.get("content")
            if isinstance(content, str) and content.strip():
                blocks.append(_block("paragraph", content, bbox))
            continue
        text = item.get("text")
        if not (isinstance(text, str) and text.strip()):
            continue  # 无可保留文本（空块）
        block_type = "other" if item_type == "aside_text" else (
            "title" if item.get("text_level") else "paragraph")
        blocks.append(_block(block_type, text, bbox))
    _apply_merge_hints(pages, layout_summary)
    return pages


def _block(block_type: str, text: str, bbox) -> dict:
    return {"type": block_type, "text": text, "table": None, "structure": None,
            "notes": [], "bbox": bbox, "merge_prev": False}


def _apply_merge_hints(pages: dict[str, list[dict]], layout_summary: dict | None) -> None:
    """把 layout 的 merge_prev 标记挂到该页第一个正文块上（跨页续接提示）。"""
    if not isinstance(layout_summary, dict):
        return
    for page_idx in layout_summary.get("merge_prev_pages") or []:
        blocks = pages.get(str(page_idx)) or []
        for block in blocks:
            if block.get("type") in ("paragraph", "title", "other"):
                block["merge_prev"] = True
                break


def summarize_layout(layout: dict | None) -> dict | None:
    """layout.json → 紧凑摘要（页尺寸 / 页是否有块 / 跨页续接页）。

    完整 layout 仍以原始文件保存在解析产物目录，此处只抽取核验所需字段。
    """
    if not isinstance(layout, dict):
        return None
    pdf_info = layout.get("pdf_info")
    if not isinstance(pdf_info, list):
        return None
    summary: dict = {"page_sizes": {}, "page_indexes": [],
                     "pages_without_blocks": [], "merge_prev_pages": []}
    for page in pdf_info:
        if not isinstance(page, dict):
            continue
        page_idx = page.get("page_idx")
        if not isinstance(page_idx, int):
            continue
        summary["page_indexes"].append(page_idx)
        size = page.get("page_size")
        if isinstance(size, list) and len(size) == 2:
            try:
                summary["page_sizes"][page_idx] = [float(size[0]), float(size[1])]
            except (TypeError, ValueError):
                pass
        blocks = page.get("para_blocks") or page.get("preproc_blocks") or []
        if not blocks:
            summary["pages_without_blocks"].append(page_idx)
        elif isinstance(blocks[0], dict) and blocks[0].get("merge_prev"):
            summary["merge_prev_pages"].append(page_idx)
    return summary


def load_mineru_blocks_from_run_file(path: str | Path) -> dict[str, list[dict]] | None:
    """从 ParseRun 的 ocr_raw.json 离线重放 → 逐页内容块（GUI 复用）。

    mineru 与 deepseek 两种引擎的运行均支持（blocks 键优先，
    deepseek 旧格式回退为按 content 重新解析）。
    """
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if payload.get("engine") == "mineru-cloud" and payload.get("blocks"):
        return {str(k): v for k, v in payload["blocks"].items()}
    if payload.get("engine") == "deepseek-ocr-cloud":
        from ocr_agent.parsing.cloud.deepseek_ocr import parse_cloud_page

        pages: dict[str, list[dict]] = {}
        for page in payload.get("pages", []):
            if page.get("status") == "ok" and "content" in page:
                pages[str(page["page_index"])] = parse_cloud_page(page["content"])
        return pages or None
    return None


class MineruClient:
    """MinerU V4 批量解析客户端（整本 PDF 一次上传）。"""

    provider = "MinerU（mineru.net）"

    def __init__(self, *, api_base: str | None = None,
                 model_version: str | None = None,
                 language: str = "ch", enable_formula: bool = True,
                 enable_table: bool = True, token: str | None = None,
                 poll_interval_s: float = 3.0, max_wait_s: float = 900.0,
                 timeout_s: float | None = None,
                 client: httpx.Client | None = None,
                 cancel_check=None) -> None:
        from ocr_agent import model_config

        self.api_base = (api_base
                         or model_config.parse_engine_field("mineru", "api_base")
                         or os.environ.get("OCR_AGENT_MINERU_API_BASE", "")
                         or API_BASE_DEFAULT).rstrip("/")
        self.model_version = (model_version
                              or model_config.parse_engine_field(
                                  "mineru", "model_version")
                              or os.environ.get("OCR_AGENT_MINERU_MODEL_VERSION", "")
                              or MODEL_VERSION_DEFAULT)
        configured_table = model_config.parse_engine_field("mineru", "enable_table")
        if enable_table and configured_table is not None:
            enable_table = str(configured_table).strip().lower() in ("true", "1", "yes")
        self.language = language
        self.enable_formula = enable_formula
        self.enable_table = enable_table
        self._token = token
        self._poll_interval_s = poll_interval_s
        self._max_wait_s = max_wait_s
        self._cancel_check = cancel_check
        timeout = timeout_s if timeout_s is not None else float(
            os.environ.get("OCR_AGENT_CLOUD_TIMEOUT_S", "180"))
        self._client = client or httpx.Client(timeout=timeout, trust_env=False)

    def endpoint(self) -> str:
        return f"{self.api_base}/file-urls/batch"

    def parse_pdf(self, pdf_path: str | Path, *, out_dir: Path,
                  state_path: Path | None = None) -> dict:
        """整本解析：返回 {"batch_id","content_list","full_md","zip_path"}。

        - 状态文件记录 batch_id：轮询超时后，下次调用优先按 batch_id 查询
          已有任务，绝不自动重新提交；
        - cancel_check 每圈轮询调用，返回 True → MineruError("CANCELLED")。
        """
        pdf = Path(pdf_path)
        if not pdf.is_file():
            raise MineruError("BAD_REQUEST", f"文件不存在: {pdf}")
        mock = _mock_response()
        if mock is not None:  # 测试钩子：模拟响应，零网络请求
            content_list = mock.get("content_list") or []
            layout = mock.get("layout") if isinstance(mock.get("layout"), dict) else None
            return {"batch_id": "mock-batch", "content_list": content_list,
                    "full_md": mock.get("full_md", ""), "zip_path": None,
                    "layout": layout, "layout_summary": summarize_layout(layout),
                    "layout_path": None,
                    "model_version": mock.get("model_version", self.model_version)}

        token = self._token if self._token is not None else resolve_mineru_token()
        if not token:
            raise MineruError("CLOUD_KEY_MISSING",
                              "MinerU API Token 未配置（凭据管理器 "
                              "OcrAgent:mineru_api_token 或环境变量 MINERU_API_TOKEN）")

        batch_id: str | None = None
        resumed = False
        if state_path is not None and state_path.is_file():
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
            except ValueError:
                state = None
            if isinstance(state, dict) and state.get("batch_id") \
                    and state.get("state") == "unknown":
                # 超时遗留任务：优先按已有 batch_id 查询，不重新提交
                batch_id = str(state["batch_id"])
                resumed = True

        started = time.perf_counter()
        if batch_id is None:
            grant = self._request_upload(pdf, token)
            batch_id = grant.batch_id
            self._save_state(state_path, batch_id, "unknown")
            self._upload_file(pdf, grant.upload_url, token)
        try:
            zip_url = self._poll_until_done(batch_id, token)
        except MineruError:
            raise  # 状态文件保留（unknown），下次优先查询
        self._save_state(state_path, batch_id, "done")
        zip_path, artifact_dir = self._download_and_extract(
            zip_url, pdf, out_dir, resumed=resumed)
        full_md, content_list, layout, layout_path = _read_artifacts(artifact_dir)
        if not full_md and not content_list:
            raise MineruError("NO_ARTIFACTS",
                              f"任务完成但结果包中无 full.md 与 content_list（{artifact_dir}）")
        return {"batch_id": batch_id, "content_list": content_list,
                "full_md": full_md, "zip_path": str(zip_path),
                "artifact_dir": str(artifact_dir), "resumed": resumed,
                "layout": layout, "layout_summary": summarize_layout(layout),
                "layout_path": str(layout_path) if layout_path else None,
                "model_version": self.model_version,
                "elapsed_seconds": round(time.perf_counter() - started, 3)}

    # ---- 步骤实现（复用旧项目已验证逻辑） ----

    def _save_state(self, state_path: Path | None, batch_id: str, state: str) -> None:
        if state_path is None:
            return
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps({"batch_id": batch_id, "state": state},
                                         ensure_ascii=False), encoding="utf-8")

    def _check_cancel(self, batch_id: str | None) -> None:
        if self._cancel_check is not None and self._cancel_check():
            raise MineruError("CANCELLED", "用户取消（云端任务已中止，不再轮询）",
                              batch_id=batch_id)

    def _request_upload(self, pdf: Path, token: str) -> "object":
        payload = {
            "enable_formula": self.enable_formula,
            "enable_table": self.enable_table,
            "language": self.language,
            "model_version": self.model_version,
            "files": [{"name": pdf.name, "is_ocr": True}],
        }
        try:
            response = self._client.post(
                f"{self.api_base}/file-urls/batch", json=payload,
                headers={"Authorization": f"Bearer {token}"})
        except httpx.TimeoutException as exc:
            raise MineruError("CLOUD_TIMEOUT", f"申请上传链接超时: {exc}") from exc
        except httpx.HTTPError as exc:
            raise MineruError("CLOUD_NETWORK", f"申请上传链接网络错误: {exc}") from exc
        body = _parse_json(response)
        if response.status_code in (401, 403):
            raise MineruError("CLOUD_AUTH", f"云端认证失败（HTTP {response.status_code}）")
        if int(body.get("code", -1)) != 0:
            raise MineruError("SUBMIT_FAILED",
                              f"申请上传链接失败: code={body.get('code')} "
                              f"msg={body.get('msg')}")
        data = body.get("data") or {}
        batch_id = str(data.get("batch_id") or "")
        urls = data.get("file_urls") or []
        if not batch_id or not urls:
            raise MineruError("PROTOCOL",
                              f"响应缺少 batch_id/file_urls: {str(body)[:300]}")
        return _UploadGrant(batch_id=batch_id, upload_url=str(urls[0]))

    def _upload_file(self, pdf: Path, upload_url: str, token: str) -> None:
        blob = pdf.read_bytes()
        # OSS 预签名上传：不能带 Content-Type（旧项目实测坑位）
        try:
            response = self._client.put(
                upload_url, content=blob,
                headers={"Content-Length": str(len(blob)),
                         "Authorization": f"Bearer {token}"})
        except httpx.TimeoutException as exc:
            raise MineruError("CLOUD_TIMEOUT", f"上传 PDF 超时: {exc}") from exc
        except httpx.HTTPError as exc:
            raise MineruError("CLOUD_NETWORK", f"上传 PDF 网络错误: {exc}") from exc
        if response.status_code >= 400:
            raise MineruError("UPLOAD_FAILED",
                              f"上传 PDF 失败（HTTP {response.status_code}）")

    def _poll_until_done(self, batch_id: str, token: str) -> str:
        deadline = time.perf_counter() + self._max_wait_s
        last_state = ""
        while True:
            self._check_cancel(batch_id)
            try:
                response = self._client.get(
                    f"{self.api_base}/extract-results/batch/{batch_id}",
                    headers={"Authorization": f"Bearer {token}"})
            except httpx.TimeoutException as exc:
                raise MineruError("CLOUD_TIMEOUT", f"轮询超时: {exc}",
                                  batch_id=batch_id) from exc
            except httpx.HTTPError as exc:
                raise MineruError("CLOUD_NETWORK", f"轮询网络错误: {exc}",
                                  batch_id=batch_id) from exc
            body = _parse_json(response)
            items = ((body.get("data") or {}).get("extract_result")) or []
            item = items[0] if items else {}
            state = str(item.get("state") or "")
            last_state = state
            if state in _DONE_STATES:
                zip_url = str(item.get("full_zip_url") or "")
                if not zip_url:
                    raise MineruError("PROTOCOL", "任务完成但缺少 full_zip_url",
                                      batch_id=batch_id)
                return zip_url
            if state in _FAIL_STATES:
                raise MineruError("TASK_FAILED",
                                  f"云端解析失败: {item.get('err_msg') or 'unknown'}",
                                  batch_id=batch_id)
            if time.perf_counter() > deadline:
                raise MineruError(
                    "CLOUD_POLL_TIMEOUT",
                    f"轮询超时（{self._max_wait_s:.0f}s，最后状态 {last_state!r}）；"
                    f"已有任务 batch_id={batch_id}，可稍后按该 ID 查询，不重新提交",
                    batch_id=batch_id)
            time.sleep(self._poll_interval_s)

    def _download_and_extract(self, zip_url: str, pdf: Path, out_dir: Path,
                              *, resumed: bool = False) -> tuple[Path, Path]:
        """下载结果 zip（stdlib http.client，CDN 兼容）并安全解压。"""
        content = _download_bytes(zip_url)
        out_dir.mkdir(parents=True, exist_ok=True)
        zip_path = out_dir / f"{pdf.stem}.mineru.zip"
        zip_path.write_bytes(content)
        _safe_extract(zip_path, out_dir)
        return zip_path, out_dir


class _UploadGrant:
    __slots__ = ("batch_id", "upload_url")

    def __init__(self, batch_id: str, upload_url: str) -> None:
        self.batch_id = batch_id
        self.upload_url = upload_url


def _parse_json(response: httpx.Response) -> dict:
    try:
        body = response.json()
    except ValueError as exc:
        raise MineruError("PROTOCOL", f"响应非 JSON: {exc}") from exc
    if not isinstance(body, dict):
        raise MineruError("PROTOCOL",
                          f"响应 JSON 不是对象: {type(body).__name__}")
    return body


def _download_bytes(zip_url: str, *, timeout_s: float = 300.0) -> bytes:
    """标准库 http.client 下载（该 CDN 对 httpx TLS 握手断开，旧项目实测结论）。"""
    import http.client
    import urllib.parse

    parts = urllib.parse.urlsplit(zip_url)
    conn_cls = (http.client.HTTPSConnection if parts.scheme == "https"
                else http.client.HTTPConnection)
    conn = conn_cls(parts.netloc, timeout=timeout_s)
    try:
        target = parts.path + (f"?{parts.query}" if parts.query else "")
        conn.request("GET", target, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
            "Accept": "*/*", "Connection": "close"})
        resp = conn.getresponse()
        if resp.status != 200:
            body = resp.read().decode("utf-8", "replace")[:300]
            raise MineruError("DOWNLOAD_FAILED",
                              f"下载结果包 HTTP {resp.status}: {body}")
        return resp.read()
    except OSError as exc:
        raise MineruError("DOWNLOAD_FAILED",
                          f"下载结果包网络错误（{parts.netloc}）: {exc}") from exc
    finally:
        conn.close()


def _safe_extract(zip_path: Path, out_dir: Path) -> None:
    """安全解压：拒绝绝对路径/..//反斜杠/符号链接成员，限制总体积。"""
    total = 0
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = info.filename
            if name.startswith(("/", "\\")) or ":" in name.split("/")[0]:
                raise MineruError("ZIP_UNSAFE", f"结果包含绝对路径成员: {name!r}")
            pure = Path(name)
            if ".." in pure.parts or "\\" in name:
                raise MineruError("ZIP_UNSAFE", f"结果包含不安全路径成员: {name!r}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise MineruError("ZIP_UNSAFE", f"结果包含符号链接成员: {name!r}")
            total += info.file_size
            if total > _ZIP_TOTAL_SIZE_CAP:
                raise MineruError("ZIP_UNSAFE", "解压总体积超过上限（512MB）")
        for info in zf.infolist():
            name = info.filename
            if name.endswith("/"):
                continue
            dest = out_dir / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(zf.read(info))


def _read_artifacts(out_dir: Path) -> tuple[str, list, dict | None, Path | None]:
    """读取解压产物：full.md、content_list JSON、layout JSON（缺失容忍）。"""
    md_file = next(iter(sorted(out_dir.rglob("full.md"))), None)
    full_md = (md_file.read_text(encoding="utf-8", errors="replace")
               if md_file else "")
    content_list: list = []
    cl_file = next(iter(sorted(out_dir.rglob("*content_list.json"))), None)
    if cl_file is not None:
        try:
            value = json.loads(cl_file.read_text(encoding="utf-8", errors="replace"))
            if isinstance(value, list):
                content_list = value
        except ValueError:
            content_list = []
    layout = None
    lay_file = next(iter(sorted(out_dir.rglob("layout.json"))), None)
    if lay_file is not None:
        try:
            value = json.loads(lay_file.read_text(encoding="utf-8", errors="replace"))
            if isinstance(value, dict):
                layout = value
        except ValueError:
            layout = None
    return full_md, content_list, layout, lay_file
