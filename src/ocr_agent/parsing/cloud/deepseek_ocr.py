"""DeepSeek-OCR 云端客户端（硅基流动），复用旧项目已验证逻辑。

复用自旧项目（只读参考，重写为新工程契约）：
- ``adapters/deepseek.py``：SiliconFlow ``/chat/completions``、模型
  ``deepseek-ai/DeepSeek-OCR``、grounding prompt、页面图像 base64 输入；
- ``llm/provider.py::resolve_api_key``：环境变量优先、Windows 凭据管理器兜底
  （目标 ``OcrAgent:deepseek_api_key``，阶段 0 已核实存在）。

安全与行为约定：
- **不自动重试**：每次云端调用都可能产生费用，超时/失败如实报错；
- ``trust_env=False``：请求不经过系统代理；
- 密钥只存在于内存与单次请求头，不打印、不落盘、不进日志；
- 模型输出含 ``<|ref|>/<|det|>`` 坐标标记：坐标语义未经验证，本轮仅保存
  原文与标记到原始产物，IR 一律 page_only（不伪造位置）；
- 测试钩子 ``OCR_AGENT_DEEPSEEK_MOCK_RESPONSE``（JSON 文件）：设置后不发
  网络请求，直接返回文件内容（仅用于模拟联调）。
"""

from __future__ import annotations

import base64
import html as _htmllib
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

API_BASE_DEFAULT = "https://api.siliconflow.cn/v1"
MODEL_ID_DEFAULT = "deepseek-ai/DeepSeek-OCR"
PROMPT = "<|grounding|>Convert the document to markdown."
CREDENTIAL_TARGET = "OcrAgent:deepseek_api_key"
_MOCK_ENV = "OCR_AGENT_DEEPSEEK_MOCK_RESPONSE"


class CloudOcrError(RuntimeError):
    """云端识别的稳定错误（code 用于上层与测试断言）。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass
class CloudOcrPageResult:
    page_index: int
    status: str                       # ok | failed
    content: str = ""
    usage: dict = field(default_factory=dict)
    request_id: str | None = None
    model: str | None = None
    elapsed_seconds: float | None = None
    error: str | None = None


# ---------------------------------------------------------------------------
# 密钥解析（环境变量优先，Windows 凭据管理器兜底；值不打印）


def resolve_deepseek_key() -> str:
    from ocr_agent import model_config

    configured = model_config.parse_engine_field("deepseek", "api_key")
    if configured:
        return configured
    for name in ("OCR_AGENT_DEEPSEEK_API_KEY", "SILICONFLOW_API_KEY",
                 "DEEPSEEK_API_KEY"):
        value = (os.environ.get(name) or "").strip()
        if value:
            return value
    if os.name == "nt":
        return (_cred_read(CREDENTIAL_TARGET) or "").strip()
    return ""


def _cred_read(target: str) -> str | None:
    """读取 Windows 凭据管理器条目（Generic）。

    注意：必须显式声明 argtypes/restype —— 否则 ctypes 会把
    ``POINTER(CREDENTIAL)`` 的地址当成结构体本身，读到的 CredentialBlobSize
    恒为 0（历史缺陷，任务包3 修复）。
    """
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

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    advapi32.CredReadW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD,
                                   wintypes.DWORD,
                                   ctypes.POINTER(ctypes.POINTER(CREDENTIAL))]
    advapi32.CredReadW.restype = wintypes.BOOL
    advapi32.CredFree.argtypes = [ctypes.c_void_p]
    advapi32.CredFree.restype = None

    credential = ctypes.POINTER(CREDENTIAL)()
    if not advapi32.CredReadW(target, 1, 0, ctypes.byref(credential)):
        return None
    try:
        size = credential.contents.CredentialBlobSize
        if not size:
            return ""
        blob = ctypes.string_at(credential.contents.CredentialBlob, size)
        return blob.decode("utf-16-le", errors="replace").strip("\x00").strip()
    finally:
        advapi32.CredFree(credential)


# ---------------------------------------------------------------------------
# 模型输出清理与块级解析（v2，依据真实响应结构）：
#   <|ref|>类别<|/ref|><|det|>[[x1,y1,x2,y2]]<|/det|>\n<内容>\n\n<内容>
# 原始 content 全文保留在 ocr_raw.json；本函数只产出可读正文。


def clean_cloud_text(content: str) -> tuple[str, list[str]]:
    """移除 grounding/ref/det 标记（含闭合标签与类别标签），返回 (可读文本, det 原文)。"""
    text = content.replace("<|grounding|>", "")
    det_blocks = re.findall(r"<\|det\|>\s*(\[\[.*?\]\])", text, flags=re.S)
    text = re.sub(r"<\|ref\|>[^<]*<\|/ref\|>", "", text)          # 成对 ref 及其类别标签
    text = re.sub(r"<\|det\|>\s*\[\[.*?\]\]\s*<\|/det\|>", "", text, flags=re.S)
    text = re.sub(r"<\|det\|>\s*\[\[.*?\]\]", "", text, flags=re.S)  # 无闭合的兜底
    text = text.replace("<|/ref|>", "").replace("<|/det|>", "")
    text = text.replace("<|ref|>", "").replace("<|det|>", "")
    return text.strip(), det_blocks


# 标志块：<|ref|>类别<|/ref|><|det|>[[x1,y1,x2,y2]]<|/det|>，其后的文本属于该块
_MARKER_RE = re.compile(
    r"<\|ref\|>(?P<label>[^<]*)(?:<\|/ref\|>)?\s*"
    r"<\|det\|>\s*(?P<det>\[\[[^\]]*\]\])\s*(?:<\|/det\|>)?", re.S)
_BULLET_RE = re.compile(r"^\s*(?:[-*•·]|\u2022)\s+")
_STRAY_MARKER_RE = re.compile(r"<\|[^|<>]{0,20}\|>")


def _det_values(raw: str) -> list[float] | None:
    values = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", raw)]
    return values if len(values) == 4 else None


def cleaned_with_markers(content: str) -> tuple[str, list[tuple[int, list[float]]], bool]:
    """清理标记并记录每个 det 在可读文本中的偏移。

    返回 (可读文本, [(文本偏移, det 原始 4 值)], 映射是否可靠)。
    无法配对的残留标记会破坏偏移对应关系，此时映射标记为不可靠
    （调用方不得据此生成坐标，只能退回 page_only）。
    """
    chunks: list[str] = []
    marks: list[tuple[int, list[float]]] = []
    length = 0
    position = 0
    for match in _MARKER_RE.finditer(content):
        piece = content[position:match.start()].replace("<|grounding|>", "")
        chunks.append(piece)
        length += len(piece)
        values = _det_values(match.group("det") or "")
        if values:
            marks.append((length, values))
        position = match.end()
    tail = content[position:].replace("<|grounding|>", "")
    chunks.append(tail)
    text = "".join(chunks)
    reliable = True
    if _STRAY_MARKER_RE.search(text):
        text = _STRAY_MARKER_RE.sub("", text)
        reliable = False
    return text, marks, reliable


def _block_bbox(marks: list[tuple[int, list[float]]], offset: int) -> list[float] | None:
    """取块起始位置之前最近的标志块坐标（模型输出：标志在前、内容在后）。"""
    found: list[float] | None = None
    for mark_offset, values in marks:
        if mark_offset <= offset:
            found = values
        else:
            break
    return found


def cloud_blocks(content: str) -> list[dict]:
    """把清理后的文本切成内容块（空行分块），并带上标志块坐标。

    返回 [{"type": title|paragraph|list_item|table, "text": 可读文本,
          "table_html": 原始HTML|None, "bbox": 标志块 det 原始值|None,
          "label": 模型类别标签|None}]。
    表格（<table> HTML）保留原始文字；能否结构化由 parse_html_table 判定。
    ``bbox`` 为 0–1000 网格原始值，语义须经 coords.check_det_grid 核实后
    才可换算为 IR 坐标（本函数不做任何单位假设）。
    """
    cleaned, marks, mapping_reliable = cleaned_with_markers(content)
    blocks: list[dict] = []
    position = 0
    for match in re.finditer(r"\n\s*\n", cleaned):
        _emit_block(cleaned[position:match.start()], position, marks,
                    mapping_reliable, blocks)
        position = match.end()
    _emit_block(cleaned[position:], position, marks, mapping_reliable, blocks)
    return blocks


def _emit_block(raw_block: str, offset: int, marks: list[tuple[int, list[float]]],
                mapping_reliable: bool, blocks: list[dict]) -> None:
    """把一个原始片段转成内容块（可能拆分为多个列表项）。"""
    stripped = raw_block.strip()
    if not stripped:
        return
    start = offset + (len(raw_block) - len(raw_block.lstrip()))
    bbox = _block_bbox(marks, start) if mapping_reliable else None
    if stripped.startswith("<table"):
        blocks.append({"type": "table", "text": stripped, "table_html": stripped,
                       "bbox": bbox, "label": "table"})
        return
    # markdown 图片占位（识别自页面图形）不入正文
    text = "\n".join(line for line in stripped.splitlines()
                     if not line.strip().startswith("![")).strip()
    if not text:
        return
    if text.startswith("#"):
        title = text.lstrip("#").strip()
        blocks.append({"type": "title", "text": title or text, "table_html": None,
                       "bbox": bbox, "label": "title"})
        return
    lines = [line for line in text.splitlines() if line.strip()]
    if lines and all(_BULLET_RE.match(line) for line in lines):
        # 列表项：去掉项目符号后逐条成块，保留原有文字（不改写、不合并）
        for line in lines:
            item = _BULLET_RE.sub("", line).strip()
            if item:
                blocks.append({"type": "list_item", "text": item,
                               "table_html": None, "bbox": bbox, "label": "list"})
        return
    blocks.append({"type": "paragraph", "text": text, "table_html": None,
                   "bbox": bbox, "label": "paragraph"})


def parse_html_table(html: str, *, allow_ragged: bool = False) -> dict | None:
    """解析模型输出的 <table> HTML 为行列网格；不可靠时返回 None。

    支持 rowspan/colspan 与单元格内 <br>（转为换行）。所有数据行经网格
    归一化后列数一致才认定可靠，否则返回 None。

    ``allow_ragged=True``（任务包2 · T2-04）：源表格行列不一致时**保留
    已确认的单元格文字**、把冲突单元格放到下一个可用列，并在返回值中标记
    ``ragged/conflicts``，由调用方把结构标为 partial —— 只丢掉不可靠的
    "结构"这一层，绝不丢弃或补写任何单元格文字。
    """
    from html.parser import HTMLParser

    class _TableParser(HTMLParser):
        def __init__(self) -> None:
            super().__init__(convert_charrefs=True)
            self.rows: list[list[dict]] = []
            self._row: list[dict] | None = None
            self._cell: dict | None = None

        def handle_starttag(self, tag, attrs):
            tag = tag.lower()
            if tag == "tr":
                self._row = []
            elif tag in ("td", "th") and self._row is not None:
                attrs_dict = dict(attrs)
                self._cell = {
                    "text": "", "row_span": max(1, int(attrs_dict.get("rowspan", 1))),
                    "col_span": max(1, int(attrs_dict.get("colspan", 1))),
                }
            elif tag == "br" and self._cell is not None:
                self._cell["text"] += "\n"

        def handle_endtag(self, tag):
            tag = tag.lower()
            if tag in ("td", "th") and self._cell is not None:
                self._row.append(self._cell)
                self._cell = None
            elif tag == "tr" and self._row is not None:
                if self._row:
                    self.rows.append(self._row)
                self._row = None

        def handle_data(self, data):
            if self._cell is not None:
                self._cell["text"] += data

    parser = _TableParser()
    try:
        parser.feed(html)
        parser.close()
    except Exception:
        return None
    rows = parser.rows
    if not rows:
        return None

    # 网格归一化：rowspan/colspan 占位，确定总列数并检测重叠冲突
    occupied: set[tuple[int, int]] = set()
    cells: list[dict] = []
    columns = 0
    conflicts = 0
    ragged = False
    clamped = 0
    for r, row in enumerate(rows):
        col = 0
        for cell in row:
            while (r, col) in occupied:
                col += 1
            overlap = False
            for dr in range(cell["row_span"]):
                for dc in range(cell["col_span"]):
                    if (r + dr, col + dc) in occupied:
                        overlap = True
                        break
                if overlap:
                    break
            if overlap:
                if not allow_ragged:
                    return None  # 结构冲突，不可靠
                conflicts += 1
                ragged = True
                # 只占用尚未被占用的槽位，已确认文字一律保留
                for dr in range(cell["row_span"]):
                    for dc in range(cell["col_span"]):
                        slot = (r + dr, col + dc)
                        if slot not in occupied:
                            occupied.add(slot)
            else:
                for dr in range(cell["row_span"]):
                    for dc in range(cell["col_span"]):
                        occupied.add((r + dr, col + dc))
            cells.append({
                "row": r, "col": col, "row_span": cell["row_span"],
                "col_span": cell["col_span"],
                "text": cell["text"].strip(),
            })
            col += cell["col_span"]
        columns = max(columns, col)
    if columns < 1:
        return None
    for cell in cells:
        if cell["row"] + cell["row_span"] > len(rows):
            if not allow_ragged:
                return None
            # 结构不完整：跨行只能截断到表尾，并在 notes 中说明（不改文字）
            cell["row_span"] = max(1, len(rows) - cell["row"])
            clamped += 1
            ragged = True
        if cell["col"] + cell["col_span"] > columns:
            columns = cell["col"] + cell["col_span"]
            ragged = True
    covered = sum(1 for r in range(len(rows)) for c in range(columns)
                  if (r, c) in occupied)
    missing = max(0, len(rows) * columns - covered)
    return {"rows": len(rows), "columns": columns, "cells": cells,
            "ragged": ragged, "conflicts": conflicts, "missing": missing,
            "clamped": clamped}


def table_readable_text(parsed: dict) -> str:
    """结构化表格的可读文本（每行单元格用 | 分隔；跨行单元格只在原行出现）。"""
    grid: dict[tuple[int, int], str] = {
        (cell["row"], cell["col"]): cell["text"].replace("\n", " ⏎ ")
        for cell in parsed["cells"]
    }
    lines = []
    for row in range(parsed["rows"]):
        parts = [grid.get((row, col), "") for col in range(parsed["columns"])]
        if any(parts):
            lines.append(" | ".join(parts))
    return "\n".join(lines) or "（空表格）"


EMPTY_CELL_WARN_RATIO = 0.3


def table_plain_text(html_text: str) -> str:
    """HTML 表格 → 纯文本（保留全部单元格文字，不还原行列结构）。"""
    if not isinstance(html_text, str) or not html_text.strip():
        return ""
    text = re.sub(r"(?i)<br\s*/?>", "\n", html_text)
    text = re.sub(r"(?i)</t[dh]>", " | ", text)
    text = re.sub(r"(?i)</tr>", "\n", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = _htmllib.unescape(text)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line.strip(" |") for line in lines if line.strip(" |")).strip()


def table_quality_notes(parsed: dict) -> list[str]:
    """表格内容/结构质量提示（只描述实测事实，不推断缺失内容）。"""
    notes: list[str] = []
    cells = parsed.get("cells") or []
    rows = int(parsed.get("rows") or 0)
    columns = int(parsed.get("columns") or 0)
    if parsed.get("conflicts"):
        notes.append(f"源表格有 {parsed['conflicts']} 处单元格重叠，结构不完整")
    if parsed.get("ragged"):
        notes.append("源表格各行列数不一致，结构按最宽行保留")
    if parsed.get("missing"):
        notes.append(f"有 {parsed['missing']} 个单元格位置在源表格中缺失")
    if parsed.get("clamped"):
        notes.append(f"有 {parsed['clamped']} 处跨行超出表尾，已按表尾截断")
    empty = sum(1 for cell in cells if not str(cell.get("text", "")).strip())
    if cells and empty / len(cells) > EMPTY_CELL_WARN_RATIO:
        notes.append(
            f"空单元格 {empty}/{len(cells)}（{empty / len(cells):.0%}），内容可能不完整")
    elif empty:
        notes.append(f"含 {empty} 个空单元格（源表格即为空）")
    if rows <= 1 and columns > 1:
        notes.append("仅识别到 1 行，表头/数据行可能缺失")
    return notes


def build_table_from_html(html_text: str) -> dict:
    """HTML 表格 → {"text","table","structure","notes"}。

    - 结构自洽 → structure="verified"；
    - 行列不一致但单元格文字可用 → structure="partial"（保留可信文字，
      标记结构不完整，不补写任何内容）；
    - 完全无法解析 → table=None，仅保留原文文字。
    """
    parsed = parse_html_table(html_text) if isinstance(html_text, str) else None
    structure = "verified"
    if parsed is None:
        parsed = (parse_html_table(html_text, allow_ragged=True)
                  if isinstance(html_text, str) else None)
        structure = "partial"
    if parsed is None:
        return {"text": table_plain_text(html_text), "table": None,
                "structure": None,
                "notes": ["表格结构无法还原，仅保留原文文字（不虚构行列与单元格）"]}
    return {"text": table_readable_text(parsed), "table": parsed,
            "structure": structure, "notes": table_quality_notes(parsed)}


def parse_cloud_page(content: str) -> list[dict]:
    """云端识别文本 → 有序内容块列表。

    每块：{"type": title|paragraph|list_item|table, "text": 可读文本,
          "table": 结构化表格 dict 或 None, "structure": verified|partial|None,
          "notes": [质量提示], "bbox": det 原始值|None}。
    供解析器与 GUI 复用（同一实现，展示与 IR 一致）。
    """
    blocks: list[dict] = []
    for info in cloud_blocks(content):
        if info["type"] == "table":
            built = build_table_from_html(info["table_html"] or "")
            blocks.append({"type": "table", "text": built["text"],
                           "table": built["table"],
                           "structure": built["structure"],
                           "notes": built["notes"],
                           "bbox": info.get("bbox")})
            continue
        blocks.append({"type": info["type"], "text": info["text"], "table": None,
                       "structure": None, "notes": [],
                       "bbox": info.get("bbox")})
    return blocks


def load_cloud_blocks_from_run_file(path: str | Path) -> dict[str, list[dict]] | None:
    """从 ParseRun 的 ocr_raw.json 离线重放云端识别文本 → 逐页内容块。

    仅支持 deepseek-ocr-cloud 引擎的运行；文件缺失/格式不符返回 None
    （调用方回退为纯文本展示）。只读文件，不发网络请求。
    """
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if payload.get("engine") != "deepseek-ocr-cloud":
        return None
    pages: dict[str, list[dict]] = {}
    for page in payload.get("pages", []):
        if page.get("status") == "ok" and "content" in page:
            pages[str(page["page_index"])] = parse_cloud_page(page["content"])
    return pages or None


class DeepSeekOcrClient:
    """页面级云端 OCR 客户端（一页图像一次请求）。"""

    provider = "DeepSeek-OCR（由硅基流动提供）"

    def __init__(self, *, api_base: str | None = None, model_id: str | None = None,
                 api_key: str | None = None, timeout_s: float | None = None,
                 client: httpx.Client | None = None) -> None:
        from ocr_agent import model_config

        self.api_base = (api_base
                         or model_config.parse_engine_field("deepseek", "api_base")
                         or os.environ.get("OCR_AGENT_DEEPSEEK_API_BASE", "")
                         or API_BASE_DEFAULT).rstrip("/")
        self.model_id = (model_id
                         or model_config.parse_engine_field("deepseek", "model_id")
                         or os.environ.get("OCR_AGENT_DEEPSEEK_MODEL", "")
                         or MODEL_ID_DEFAULT)
        self._api_key = api_key
        timeout = timeout_s if timeout_s is not None else float(
            os.environ.get("OCR_AGENT_CLOUD_TIMEOUT_S", "180"))
        self._client = client or httpx.Client(timeout=timeout, trust_env=False)

    def endpoint(self) -> str:
        return f"{self.api_base}/chat/completions"

    def send_page(self, image_path: str | Path, page_index: int,
                  cancel_check=None) -> CloudOcrPageResult:
        """识别一页图像。失败以 status=failed 返回，绝不自动重发。"""
        started = time.perf_counter()

        mock = _mock_response()
        if mock is not None:  # 测试钩子：模拟响应，零网络请求
            return CloudOcrPageResult(
                page_index=page_index, status="ok",
                content=str(mock.get("content", "")),
                usage=mock.get("usage") or {},
                model=mock.get("model", self.model_id),
                elapsed_seconds=round(time.perf_counter() - started, 3),
            )

        api_key = self._api_key if self._api_key is not None else resolve_deepseek_key()
        if not api_key:
            return self._failed(page_index, "CLOUD_KEY_MISSING",
                                "DeepSeek-OCR API Key 未配置（凭据管理器 "
                                "OcrAgent:deepseek_api_key 或环境变量 SILICONFLOW_API_KEY）")
        image_b64 = _read_image_as_b64(image_path)
        if image_b64 is None:
            return self._failed(page_index, "BAD_REQUEST",
                                f"页面图像不存在或无法读取: {image_path}")

        payload = {
            "model": self.model_id,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                    {"type": "text", "text": PROMPT},
                ],
            }],
        }
        headers = {"Authorization": f"Bearer {api_key}"}
        if cancel_check is None:
            try:
                response = self._client.post(self.endpoint(), json=payload,
                                             headers=headers)
            except httpx.TimeoutException as exc:
                return self._failed(page_index, "CLOUD_TIMEOUT",
                                    f"云端请求超时（不自动重发）: {exc}")
            except httpx.HTTPError as exc:
                return self._failed(page_index, "CLOUD_NETWORK",
                                    f"云端网络错误（不自动重发）: {exc}")
        else:
            # 看门狗模式（任务包5 P0）：请求在独立线程执行，取消轮询 0.2s，
            # 命中即断开连接——单页请求不再占住 Worker 直到超时
            import threading

            box: dict = {}
            client = httpx.Client(timeout=self._client.timeout, trust_env=False)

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
                        client.close()
                    except Exception:
                        pass
                    return self._failed(page_index, "CLOUD_CANCELLED",
                                        "用户取消：已中断云端识别请求")
            try:
                client.close()
            except Exception:
                pass
            exc = box.get("error")
            if exc is not None:
                if isinstance(exc, httpx.TimeoutException):
                    return self._failed(page_index, "CLOUD_TIMEOUT",
                                        f"云端请求超时（不自动重发）: {exc}")
                if isinstance(exc, httpx.HTTPError):
                    return self._failed(page_index, "CLOUD_NETWORK",
                                        f"云端网络错误（不自动重发）: {exc}")
                raise exc
            response = box.get("response")
        elapsed = round(time.perf_counter() - started, 3)

        if response.status_code in (401, 403):
            return self._failed(page_index, "CLOUD_AUTH",
                                f"云端认证失败（HTTP {response.status_code}）")
        if response.status_code == 429:
            return self._failed(page_index, "CLOUD_RATE_LIMIT",
                                "云端限流（HTTP 429），不自动重发")
        if response.status_code >= 400:
            return self._failed(page_index, f"CLOUD_HTTP_{response.status_code}",
                                f"云端错误: {response.text[:200]}")
        try:
            body = response.json()
        except ValueError:
            return self._failed(page_index, "CLOUD_PROTOCOL", "响应非 JSON")
        try:
            content = body["choices"][0]["message"].get("content", "") or ""
        except (KeyError, IndexError, TypeError):
            return self._failed(page_index, "CLOUD_PROTOCOL",
                                "响应缺少 choices[0].message.content")
        usage = body.get("usage") or {}
        return CloudOcrPageResult(
            page_index=page_index, status="ok", content=content,
            usage={"prompt_tokens": usage.get("prompt_tokens", 0) or 0,
                   "completion_tokens": usage.get("completion_tokens", 0) or 0,
                   "total_tokens": usage.get("total_tokens", 0) or 0},
            request_id=str(body.get("id") or "") or None,
            model=self.model_id, elapsed_seconds=elapsed,
        )

    def _failed(self, page_index: int, code: str, message: str) -> CloudOcrPageResult:
        return CloudOcrPageResult(page_index=page_index, status="failed",
                                  error=f"{code}: {message}")


def _read_image_as_b64(image_path: str | Path) -> str | None:
    path = Path(image_path)
    if not path.is_file():
        return None
    try:
        return base64.b64encode(path.read_bytes()).decode("ascii")
    except OSError:
        return None


def _mock_response() -> dict | None:
    path = os.environ.get(_MOCK_ENV, "").strip()
    if not path:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))
