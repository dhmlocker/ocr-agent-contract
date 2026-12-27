"""自定义 OpenAI 兼容视觉 OCR 引擎（任务包 8：可配置的新解析引擎）。

把页面图像发往用户配置的任意 OpenAI 兼容 chat/completions 端点
（image_url + 用户可编辑提示词），返回 markdown 文本 → 统一 Document IR。

如实的能力边界：
- 通用视觉模型没有 grounding 坐标：识别块全部 page_only，
  Evidence 降级为页级定位，不伪造块级坐标；
- 模型发现只提供模型 ID；**视觉输入能力必须通过实际图片请求验证**
  （画布颜色问答）——模型列表 ≠ 视觉能力列表；
- 表格结构化依赖 DeepSeek 专用输出格式，自定义引擎不做表格还原
  （markdown 表格按原文本保留）。
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import httpx
import pymupdf

from ocr_agent.model_config import ModelConfigError

DEFAULT_VISION_PROMPT = (
    "You are an OCR engine. Convert this document page image to markdown. "
    "Preserve the reading order, headings, paragraphs, lists and tables. "
    "Output ONLY the converted markdown text without any commentary."
)
VISION_PROBE_QUESTION = "What is the dominant background color of this image? Answer with one word."


def _red_canvas_png(size: int = 96) -> bytes:
    """生成纯红色画布 PNG（视觉能力探测用：回答应包含 red）。"""
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, size, size))
    red = (200, 30, 30)
    for y in range(size):
        for x in range(size):
            pix.set_pixel(x, y, red)
    return pix.tobytes("png")


def _image_data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


class CustomVisionClient:
    """自定义视觉引擎客户端（OpenAI 兼容 chat/completions，图片输入）。"""

    def __init__(self, *, api_base: str, model_id: str, api_key: str = "",
                 prompt: str = DEFAULT_VISION_PROMPT,
                 timeout_s: float = 180.0) -> None:
        self.api_base = (api_base or "").strip().rstrip("/")
        self.model_id = (model_id or "").strip()
        self.api_key = api_key or ""
        self.prompt = prompt or DEFAULT_VISION_PROMPT
        self.timeout_s = timeout_s

    def endpoint(self) -> str:
        return f"{self.api_base}/chat/completions"

    def _headers(self) -> dict:
        return ({"Authorization": f"Bearer {self.api_key}"}
                if self.api_key.strip() else {})

    def chat_text(self, text: str, max_tokens: int = 16) -> dict:
        """纯文本极小请求（连接测试：验证地址/Key/模型 ID/协议）。"""
        payload = {"model": self.model_id,
                   "messages": [{"role": "user", "content": text or "ping"}],
                   "max_tokens": max_tokens, "stream": False}
        try:
            response = httpx.post(self.endpoint(), json=payload,
                                  headers=self._headers(),
                                  timeout=self.timeout_s)
        except httpx.TimeoutException as exc:
            raise ModelConfigError("TIMEOUT", f"连接测试超时：{exc}") from exc
        except httpx.HTTPError as exc:
            raise ModelConfigError(
                "NETWORK", f"无法连接服务：{type(exc).__name__}") from exc
        if response.status_code in (401, 403):
            raise ModelConfigError(
                "AUTH_FAILED", "认证失败（401/403）：API Key 无效或无权限")
        if response.status_code == 404:
            raise ModelConfigError(
                "NOT_FOUND", "接口或模型不存在（404）：请核对接口地址与模型 ID")
        if response.status_code >= 400:
            raise ModelConfigError(
                "HTTP_ERROR",
                f"服务错误（HTTP {response.status_code}）：{response.text[:160]}")
        try:
            choices = response.json().get("choices")
        except ValueError as exc:
            raise ModelConfigError(
                "PROTOCOL_ERROR", "服务返回非 JSON 响应（接口不兼容）") from exc
        if not choices:
            raise ModelConfigError("PROTOCOL_ERROR", "响应缺少 choices")
        return {"content": str(choices[0].get("message", {}).get("content", ""))}

    def chat_image(self, png: bytes, question: str, max_tokens: int = 32) -> dict:
        """图片输入请求（视觉能力验证：实际图片 + 颜色问答）。"""
        payload = {"model": self.model_id,
                   "messages": [{"role": "user", "content": [
                       {"type": "text", "text": question},
                       {"type": "image_url",
                        "image_url": {"url": _image_data_url(png)}}]}],
                   "max_tokens": max_tokens, "stream": False}
        try:
            response = httpx.post(self.endpoint(), json=payload,
                                  headers=self._headers(),
                                  timeout=self.timeout_s)
        except httpx.TimeoutException as exc:
            raise ModelConfigError("TIMEOUT", f"图片请求超时：{exc}") from exc
        except httpx.HTTPError as exc:
            raise ModelConfigError(
                "NETWORK", f"图片请求失败：{type(exc).__name__}") from exc
        if response.status_code >= 400:
            raise ModelConfigError(
                "IMAGE_REJECTED",
                f"服务拒绝图片输入（HTTP {response.status_code}）："
                f"{response.text[:160]}")
        try:
            choices = response.json().get("choices")
        except ValueError as exc:
            raise ModelConfigError(
                "PROTOCOL_ERROR", "图片请求返回非 JSON 响应") from exc
        if not choices:
            raise ModelConfigError("PROTOCOL_ERROR", "图片响应缺少 choices")
        return {"content": str(choices[0].get("message", {}).get("content", ""))}

    def ocr_page(self, png: bytes) -> str:
        """识别一页图像 → markdown 文本（无坐标）。"""
        payload = {"model": self.model_id,
                   "messages": [{"role": "user", "content": [
                       {"type": "text", "text": self.prompt},
                       {"type": "image_url",
                        "image_url": {"url": _image_data_url(png)}}]}],
                   "stream": False}
        response = httpx.post(self.endpoint(), json=payload,
                              headers=self._headers(), timeout=self.timeout_s)
        if response.status_code >= 400:
            raise ModelConfigError(
                "OCR_FAILED",
                f"识别失败（HTTP {response.status_code}）：{response.text[:160]}")
        try:
            choices = response.json().get("choices")
        except ValueError as exc:
            raise ModelConfigError("PROTOCOL_ERROR",
                                   "识别返回非 JSON 响应") from exc
        if not choices:
            raise ModelConfigError("OCR_FAILED", "识别响应缺少 choices")
        return str(choices[0].get("message", {}).get("content", ""))


# ------------------------------------------------------------ 能力测试（配置中心）


def test_custom_engine_connection(api_base: str, model_id: str,
                                  api_key: str,
                                  timeout_s: float = 20.0) -> dict:
    """连接测试：真实文本请求（地址/Key/模型 ID/协议全链验证）。"""
    try:
        client = CustomVisionClient(api_base=api_base, model_id=model_id,
                                    api_key=api_key, timeout_s=timeout_s)
        result = client.chat_text("ping")
    except ModelConfigError as exc:
        return {"ok": False, "vision": None, "message": exc.message}
    return {"ok": True, "vision": None,
            "message": "连接成功（已发送一条极小文本请求）。"}


def test_custom_engine_vision(api_base: str, model_id: str, api_key: str,
                              timeout_s: float = 30.0) -> dict:
    """视觉输入测试：实际图片请求 + 颜色问答（红色画布应答 red）。"""
    try:
        client = CustomVisionClient(api_base=api_base, model_id=model_id,
                                    api_key=api_key, timeout_s=timeout_s)
        answer = client.chat_image(_red_canvas_png(), VISION_PROBE_QUESTION,
                                   max_tokens=16).get("content", "").lower()
    except ModelConfigError as exc:
        return {"ok": False, "vision": False, "message": exc.message}
    if "red" in answer or "红" in answer:
        return {"ok": True, "vision": True,
                "message": "视觉输入验证通过（模型正确识别红色画布）。"}
    return {"ok": True, "vision": False,
            "message": (f"图片请求成功但未能确认视觉理解（回答：{answer[:40]!r}）——"
                        "解析仍可进行，但识别质量需实际页面验证。")}


# ------------------------------------------------------------ 解析阶段（统一 IR）


def _markdown_to_blocks(md: str) -> list[dict]:
    """markdown 文本 → 统一块结构（无坐标；表格不结构化，原样保留）。"""
    blocks: list[dict] = []
    for raw_line in md.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            blocks.append({"type": "title", "text": stripped.lstrip("#").strip(),
                           "bbox": None})
        elif stripped.startswith("|"):
            blocks.append({"type": "paragraph", "text": stripped, "bbox": None})
        else:
            blocks.append({"type": "paragraph", "text": stripped, "bbox": None})
    if not blocks and md.strip():
        blocks.append({"type": "paragraph", "text": md.strip(), "bbox": None})
    return blocks


def run_custom_vision_stage(ctx, instance: dict) -> None:
    """识别阶段：逐页图像 → 自定义视觉端点 → 统一 Document IR 输入。

    ctx 为 ocr_registry.ParseStageContext（与内置引擎相同的共享结构）。
    取消逐页检查；失败页如实标记；识别块全部 page_only（无坐标）。
    """
    from ocr_agent.parsing.models import Block

    api_base = str(instance.get("api_base") or "").strip().rstrip("/")
    model_id = str(instance.get("model_id") or "").strip()
    prompt = str(instance.get("prompt") or DEFAULT_VISION_PROMPT)
    api_key = str(instance.get("api_key") or "")
    engine_id = str(instance.get("id") or "custom")
    client = CustomVisionClient(api_base=api_base, model_id=model_id,
                                api_key=api_key, prompt=prompt)

    for page_index in ctx.requested:
        if ctx.cancel_callback is not None and ctx.cancel_callback():
            from ocr_agent.parsing.runner import ParsingError

            raise ParsingError("CANCELLED",
                               "用户取消：解析已停止（未完成页未识别）")
        try:
            image = _render_page_png(ctx, page_index)
            md = client.ocr_page(image)
        except ModelConfigError as exc:
            ctx.failed_pages.append(page_index)
            ctx.page_statuses[str(page_index)] = "failed"
            ctx.page_notes.setdefault(page_index, []).append(
                f"自定义引擎识别失败：{exc.message}")
            ctx.raw["pages"].append({"index": page_index, "kind": "cloud",
                                     "ocr": "failed", "error": exc.message})
            continue
        blocks = [Block(type=b["type"], text=b["text"], bbox=None,
                        table=None, notes=[],
                        raw_bbox=None) for b in _markdown_to_blocks(md)]
        if not blocks:
            blocks.append(Block(type="other", text="（自定义引擎返回空识别结果）",
                                bbox=None, table=None))
            ctx.page_notes.setdefault(page_index, []).append(
                "自定义引擎返回空识别结果")
        ctx.cloud_pages[page_index] = blocks
        ctx.page_statuses[str(page_index)] = "ok"
        ctx.raw["pages"].append({"index": page_index, "kind": "cloud",
                                 "ocr": "ok", "engine": engine_id,
                                 "lines": len(blocks),
                                 "coords": "page_only（无 grounding 坐标）"})


def _render_page_png(ctx, page_index: int, dpi: float = 150.0) -> bytes:
    """页面 → PNG（与内置云端引擎相同的本进程渲染路径）。"""
    from ocr_agent.parsing import ocr_engine

    image = ocr_engine.extract_page_image(ctx.pdf_path, page_index,
                                          ctx.ocr_images_dir, render_dpi=dpi)
    return Path(image["path"]).read_bytes()
