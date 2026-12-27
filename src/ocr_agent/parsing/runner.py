"""ParseRun 与 DocumentIR 1.0 解析入口（阶段 2 · T2）。

- `parse_pdf(document_id, pages=None, *, engine="local", consent_callback=None,
  cloud_client=None)`：按设计第 9 节签名扩展了引擎与授权参数；
- `load_ir(parse_run_id)`：校验并加载某次解析的 DocumentIR。

引擎：
- ``local``：原生页 PyMuPDF 直接取字；扫描页交本地 OCR（paddleocr/tesseract，
  可经环境变量配置或关闭——关闭时扫描页保持 ocr_pending，不伪造文本）；
- ``deepseek``：**全部请求页**经云端 DeepSeek-OCR（硅基流动）识别；
  必须提供授权回调，未授权/拒绝 → CLOUD_CONSENT_DENIED，零网络请求；
  模型输出的 det 坐标语义未经验证，本轮一律 page_only（不伪造位置）。

通用规则：
- 每次解析生成新的 parse_run_id，产物独立目录，绝不覆盖历史；
- raw.json / ocr_raw.json（云端/本地 OCR 原始输出）/ ocr_images/ 与 ir.json 分开保存；
- 含 ocr_pending/失败页 → partial，绝不把部分成功标成完全成功。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from ocr_agent import config, db
from ocr_agent.parsing import coords, ocr_engine
from ocr_agent.parsing.cloud import (
    PROVIDER_DEEPSEEK,
    PROVIDER_MINERU,
    CloudConsentRequest,
    MineruError,
    MineruClient,
    content_list_to_pages,
    parse_cloud_page,
    require_consent,
)
from ocr_agent.parsing.cloud.deepseek_ocr import DeepSeekOcrClient
from ocr_agent.parsing.extract import (
    FULLPAGE_IMAGE_RATIO,
    MIN_NATIVE_CHARS,
    classify_page,
    extract_native_page,
)
from ocr_agent.parsing.models import (
    IR_SCHEMA_VERSION,
    DocumentIR,
    IRPage,
    IRNode,
    IRSource,
    ParseRun,
    validate_ir_dict,
)

ENGINE_ID = "pymupdf-text"
CLOUD_ENGINE_ID = "deepseek-ocr-cloud"
CLOUD_ENGINE_MINERU = "mineru-cloud"
PARSE_RUNS_DIRNAME = "parse_runs"
# 云端识别的页面渲染 DPI：固定按本进程渲染（而非抽取内嵌图像），
# 保证送识别图像与阅读器显示空间同向同比例，坐标才可核实与复用。
CLOUD_RENDER_DPI_DEFAULT = 200.0
_SENTENCE_END = "。；！？!?;：:，,、》」』”\"')）"


class ParsingError(RuntimeError):
    """解析入口的稳定错误（code 用于上层与测试断言）。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass
class Block:
    """统一的内容块形状（原生提取块、OCR 行、云端块共用）。

    ``bbox`` 只保存**已核实**的 0–1 归一化坐标；引擎原始坐标放在
    ``raw_bbox``，未核实前不得当作页面坐标使用（任务包2 · T2-03）。
    """

    type: str
    text: str
    bbox: tuple[float, float, float, float] | None
    table: dict | None = None  # 结构化表格（rows/columns/cells），仅可靠时存在
    structure: str | None = None       # 表格结构可靠度 verified|partial
    notes: list[str] = field(default_factory=list)  # 质量提示（实测事实）
    raw_bbox: list | None = None       # 引擎原始坐标（未核实）
    raw_ref: str | None = None         # 坐标来源标记（写入 IR Source.raw_ref）
    merge_prev: bool = False           # 上游标记：与上一页内容连续


def _cloud_render_dpi() -> float:
    try:
        value = float(os.environ.get("OCR_AGENT_CLOUD_RENDER_DPI", "") or
                      CLOUD_RENDER_DPI_DEFAULT)
    except ValueError:
        return CLOUD_RENDER_DPI_DEFAULT
    return value if value >= 72 else CLOUD_RENDER_DPI_DEFAULT


def _engine_version() -> str:
    version = getattr(pymupdf, "__version__", None) or getattr(
        pymupdf, "VersionBind", None) or "unknown"
    return str(version)


def _config_hash(extra: dict) -> str:
    payload = json.dumps(extra, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def _line_sort_key(line) -> tuple[float, float]:
    poly = line.poly or [[0.0, 0.0]]
    return (min(p[1] for p in poly), min(p[0] for p in poly))


# ---------------------------------------------------------------------------
# 云端坐标核实与跨页合并（任务包2 · T2-02 / T2-03）


def _layout_boxes_by_page(layout: dict | None) -> dict[int, list[list[float]]]:
    """layout.json → {页索引: [块 bbox]}，用于还原比对、判断坐标空间。"""
    boxes: dict[int, list[list[float]]] = {}
    if not isinstance(layout, dict):
        return boxes
    for page in layout.get("pdf_info") or []:
        if not isinstance(page, dict):
            continue
        page_idx = page.get("page_idx")
        if not isinstance(page_idx, int):
            continue
        collected: list[list[float]] = []
        for key in ("para_blocks", "preproc_blocks", "discarded_blocks"):
            for block in page.get(key) or []:
                if not isinstance(block, dict):
                    continue
                bbox = block.get("bbox")
                if not isinstance(bbox, list) or len(bbox) != 4:
                    continue
                try:
                    collected.append([float(v) for v in bbox])
                except (TypeError, ValueError):
                    continue
        boxes[page_idx] = collected
    return boxes


def _mineru_page_sizes(layout_summary: dict | None, page_geometry: dict,
                       requested: list[int]) -> dict[int, tuple[float, float]]:
    sizes: dict[int, tuple[float, float]] = {}
    summary_sizes = (layout_summary or {}).get("page_sizes") or {}
    for page_index in requested:
        size = summary_sizes.get(page_index)
        if isinstance(size, list) and len(size) == 2:
            try:
                sizes[page_index] = (float(size[0]), float(size[1]))
                continue
            except (TypeError, ValueError):
                pass
        geometry = page_geometry.get(page_index)
        if geometry is not None:
            sizes[page_index] = (float(geometry[0]), float(geometry[1]))
    return sizes


def _verify_mineru_coords(result: dict, requested: list[int],
                          page_geometry: dict) -> coords.CoordCheck:
    """核实 MinerU content_list 的 bbox 空间（0–1000 网格 / 页面单位）。"""
    layout_summary = result.get("layout_summary") or {}
    summary_sizes = layout_summary.get("page_sizes") or {}
    page_sizes: dict[int, tuple[float, float]] = {}
    for page_index in requested:
        geometry = page_geometry.get(page_index)
        size = summary_sizes.get(page_index)
        if isinstance(size, list) and len(size) == 2:
            try:
                page_size = (float(size[0]), float(size[1]))
            except (TypeError, ValueError):
                page_size = None
        else:
            page_size = geometry
        if page_size is None:
            continue
        if geometry is not None and not coords.aspect_matches(
                page_size[0], page_size[1], geometry[0], geometry[1]):
            return coords.CoordCheck(
                status="unverified",
                reason=(f"第 {page_index + 1} 页引擎页面尺寸与 PDF 显示尺寸长宽比不一致"
                        "（旋转/裁剪差异），坐标不可用"))
        page_sizes[page_index] = page_size

    items: list[tuple[int, list]] = []
    for item in result.get("content_list") or []:
        if not isinstance(item, dict):
            continue
        page_idx = item.get("page_idx")
        bbox = item.get("bbox")
        if page_idx in page_sizes and isinstance(bbox, list) and len(bbox) == 4:
            items.append((page_idx, bbox))
    return coords.check_bbox_space(
        items, page_sizes, _layout_boxes_by_page(result.get("layout")))


def _is_continuation(previous: tuple[int, Block], current: tuple[int, Block]) -> bool:
    """跨页续接判定：上游显式标记 + 相邻页 + 同类型 + 上段未结束。

    三个条件同时成立才合并，避免把两条独立条款拼在一起。
    """
    prev_page, prev_block = previous
    page, block = current
    if not block.merge_prev:
        return False
    if page != prev_page + 1:
        return False
    if prev_block.type not in ("paragraph", "other") \
            or block.type not in ("paragraph", "other"):
        return False
    text = prev_block.text.rstrip()
    if not text:
        return False
    return text[-1] not in _SENTENCE_END


def _merge_cross_page(pieces: list[tuple[int, Block]],
                      page_notes: dict[int, list[str]]
                      ) -> list[list[tuple[int, Block]]]:
    """把跨页续接的块合并成多来源节点组（文字原样拼接，不做改写）。"""
    groups: list[list[tuple[int, Block]]] = []
    for piece in pieces:
        if groups and _is_continuation(groups[-1][-1], piece):
            groups[-1].append(piece)
            note = ("本页首个正文块与上页内容连续（上游 merge_prev 标记），"
                    "已合并为同一节点的多段来源")
            notes = page_notes.setdefault(piece[0], [])
            if note not in notes:
                notes.append(note)
            continue
        groups.append([piece])
    return groups


def _group_text(group: list[tuple[int, Block]]) -> str:
    texts = [block.text.strip() for _, block in group]
    if len(texts) > 1 and texts[-1].startswith(texts[0]):
        return texts[-1]  # 上游已把上页文字并入本块，避免重复拼接
    return "\n".join(text for text in texts if text)


def _table_entry(block: Block, node_id: str, source_id: str, order: int) -> dict:
    table = block.table or {}
    notes = list(block.notes)
    structure = block.structure if block.structure in ("verified", "partial") else "verified"
    return {
        "id": f"tbl-{order:04d}",
        "node_id": node_id,
        "rows": int(table.get("rows") or 1),
        "columns": int(table.get("columns") or 1),
        "cells": [{**{key: value for key, value in cell.items()
                      if key in ("row", "col", "row_span", "col_span", "text")},
                   "source_ids": [source_id]}
                  for cell in table.get("cells") or []],
        "structure": structure,
        "notes": notes,
    }


def _flat(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def _check_content_consistency(cloud_pages: dict[int, list[Block]],
                               ir_nodes: list[IRNode], ir_sources: list[IRSource],
                               ir_pages: list[IRPage]) -> dict:
    """上游块 → IR 节点的一致性检查（Adapter 是否丢失有效内容）。"""
    node_by_id = {node.id: node for node in ir_nodes}
    texts_by_page: dict[int, list[str]] = {}
    for source in ir_sources:
        node = node_by_id.get(source.node_id)
        if node is not None:
            texts_by_page.setdefault(source.page, []).append(node.text)
    report: dict[int, dict] = {}
    for page_index, blocks in cloud_pages.items():
        non_empty = [block for block in blocks if block.text.strip()]
        flat_page = _flat("".join(texts_by_page.get(page_index, [])))
        missing = sum(1 for block in non_empty if _flat(block.text) not in flat_page)
        report[page_index] = {
            "upstream_blocks": len(non_empty),
            "nodes": len(texts_by_page.get(page_index, [])),
            "missing": missing,
        }
    return report


def parse_pdf(document_id: str, pages: list[int] | None = None, *,
              engine: str = "local",
              consent_callback=None,
              cloud_client=None,
              cancel_callback=None) -> ParseRun:
    # 任务包架构整改：引擎白名单来自注册表（内置 local/deepseek/mineru
    # + 用户在配置中心添加的自定义视觉引擎实例）
    from ocr_agent.parsing.ocr_registry import resolve_engine, all_engines

    if resolve_engine(engine) is None:
        raise ParsingError(
            "INVALID_ENGINE",
            f"未知解析引擎: {engine!r}（可用: "
            f"{[s.engine_id for s in all_engines()]}）")
    db_file = config.db_path()
    with db.session(db_file) as conn:
        document = db.get_document(conn, document_id)
    if document is None:
        raise ParsingError("DOCUMENT_NOT_FOUND", f"文档不存在: {document_id}")
    pdf_path = config.data_dir() / document["storage_rel_path"]
    if not pdf_path.is_file():
        raise ParsingError("DOCUMENT_FILE_MISSING", f"文档存储文件缺失: {document_id}")
    if pages is not None:
        if not pages or any(not isinstance(p, int) or p < 0 for p in pages):
            raise ParsingError("INVALID_PAGES", f"页码列表非法: {pages!r}")
        known_count = document.get("page_count")
        if known_count:
            out_of_range = [p for p in sorted(set(int(p) for p in pages)) if p >= known_count]
            if out_of_range:
                raise ParsingError(
                    "INVALID_PAGES",
                    f"页码越界: {out_of_range}（文档共 {known_count} 页，0 起）",
                )

    run_id = f"pr-{uuid.uuid4().hex[:12]}"
    run_dir = config.data_dir() / PARSE_RUNS_DIRNAME / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    ocr_images_dir = run_dir / "ocr_images"
    engine_version_base = _engine_version()
    cfg = {
        "engine": engine,
        "base_engine": ENGINE_ID,
        "min_native_chars": MIN_NATIVE_CHARS,
        "fullpage_image_ratio": FULLPAGE_IMAGE_RATIO,
    }
    config_hash = _config_hash(cfg)

    raw: dict = {
        "engine": engine,
        "engine_version": engine_version_base,
        "source_sha256": document["sha256"],
        "pages": [],
    }
    ir_pages: list[IRPage] = []
    ir_nodes: list[IRNode] = []
    ir_sources: list[IRSource] = []
    ir_tables: list[dict] = []
    page_statuses: dict[str, str] = {}
    failed_pages: list[int] = []
    order = 1
    document_error: str | None = None

    # ---- 阶段一：逐页分类（本地引擎继续做原生提取；云端引擎仅记录分类） ----
    native_nodes: dict[int, list] = {}
    scan_indexes: list[int] = []
    page_geometry: dict[int, tuple[float, float]] = {}

    try:
        pdf = pymupdf.open(str(pdf_path))
    except Exception as exc:
        document_error = f"无法打开 PDF（损坏或非 PDF）: {type(exc).__name__}: {exc}"
        raw["document_error"] = document_error
        pdf = None

    if document_error is None and pdf.needs_pass:
        document_error = "加密 PDF，无法解析"
        raw["document_error"] = document_error

    if document_error is None:
        total = pdf.page_count
        requested = sorted(set(int(p) for p in pages)) if pages is not None else list(range(total))
        out_of_range = [p for p in requested if not 0 <= p < total]
        if out_of_range:
            document_error = f"页码越界: {out_of_range}（共 {total} 页，0 起）"
            raw["document_error"] = document_error
    else:
        requested = []

    if document_error is None:
        for page_index in requested:
            page = pdf[page_index]
            page_geometry[page_index] = (
                round(float(page.rect.width), 2), round(float(page.rect.height), 2))
            classification = classify_page(page)
            if engine in ("deepseek", "mineru"):
                # 云端引擎处理全部请求页，分类仅作记录
                raw["pages"].append({
                    "index": page_index,
                    "page_kind": classification.kind,
                    "text_chars": classification.text_chars,
                })
                continue
            if classification.kind != "native":
                scan_indexes.append(page_index)
                raw["pages"].append({
                    "index": page_index,
                    "kind": "scan",
                    "text_chars": classification.text_chars,
                    "fullpage_image": classification.fullpage_image,
                    "reason": classification.reason,
                })
                continue
            try:
                nodes, blocks_raw = extract_native_page(page)
            except Exception as exc:
                failed_pages.append(page_index)
                page_statuses[str(page_index)] = "failed"
                raw["pages"].append({
                    "index": page_index, "kind": "native",
                    "error": f"{type(exc).__name__}: {exc}",
                })
                continue
            native_nodes[page_index] = nodes
            page_statuses[str(page_index)] = "ok"
            raw["pages"].append({"index": page_index, "kind": "native", **blocks_raw})
        pdf.close()

    # ---- 阶段二：识别（本地 OCR / 云端 DeepSeek-OCR / MinerU） ----
    cloud_pages: dict[int, list[Block]] = {}
    page_notes: dict[int, list[str]] = {}
    page_origin: dict[int, str] = {}
    coordinate_check: dict = {}
    ocr_config = ocr_engine.load_ocr_config()
    ocr_result = None
    ocr_note: str | None = None
    cloud_client_used: DeepSeekOcrClient | None = None

    if document_error is None and engine == "local" and scan_indexes:
        available = ocr_engine.resolve_available(ocr_config)
        if available is None:
            ocr_note = (f"OCR 引擎不可用（OCR_AGENT_OCR_ENGINE={ocr_config.engine}）："
                        "扫描页保持 ocr_pending，不产生虚构文本")
            raw["ocr_note"] = ocr_note
            for page_index in scan_indexes:
                page_statuses[str(page_index)] = "ocr_pending"
        else:
            images = [
                ocr_engine.extract_page_image(pdf_path, page_index, ocr_images_dir)
                for page_index in scan_indexes
            ]
            if cancel_callback is not None and cancel_callback():
                raise ParsingError("CANCELLED",
                                   "用户取消：本地 OCR 已停止（无结果写入）")
            try:
                ocr_result = ocr_engine.run_ocr(images, ocr_config, available)
                (run_dir / "ocr_raw.json").write_text(
                    json.dumps(ocr_result.raw, ensure_ascii=False, indent=1),
                    encoding="utf-8")
                cfg["ocr_engine"] = ocr_result.engine
            except ocr_engine.OcrError as exc:
                ocr_note = f"OCR 执行失败（{exc.code}: {exc.message}）"
                raw["ocr_note"] = ocr_note
                for page_index in scan_indexes:
                    page_statuses[str(page_index)] = "ocr_pending"
            if ocr_result is not None:
                for page_index in scan_indexes:
                    page_result = next(
                        (p for p in ocr_result.pages
                         if p.page_index == page_index), None)
                    if page_result is None or page_result.status != "ok":
                        failed_pages.append(page_index)
                        page_statuses[str(page_index)] = "failed"
                        raw["pages"].append({
                            "index": page_index, "kind": "scan", "ocr": "failed",
                            "error": page_result.error if page_result else "无结果",
                        })
                    else:
                        page_statuses[str(page_index)] = "ok"
                        raw["pages"].append({
                            "index": page_index, "kind": "scan", "ocr": "ok",
                            "lines": len(page_result.lines),
                        })

    if document_error is None and engine == "deepseek":
        client = cloud_client or DeepSeekOcrClient()
        cloud_client_used = client
        consent_request = CloudConsentRequest(
            provider=PROVIDER_DEEPSEEK,
            endpoint=client.endpoint(),
            purpose="OCR 文字识别（云端多模态模型）",
            file_name=document["original_name"],
            file_sha256=document["sha256"],
            pages=tuple(requested),
            payload_summary=f"整份文档 {len(requested)} 页页面图像（base64 编码）逐页上传",
        )
        require_consent(consent_callback, consent_request)  # 未授权 → 拒绝，零网络请求

        cloud_raw_pages: list[dict] = []
        det_report: dict[str, dict] = {}
        render_dpi = _cloud_render_dpi()
        for page_index in requested:
            # 取消检查（每页一次）：用户取消时停止剩余云端请求，立即让出 Worker
            if cancel_callback is not None and cancel_callback():
                raise ParsingError("CANCELLED",
                                   "用户取消：解析已停止（未完成页未识别，无结果写入）")
            # 固定按本进程渲染：图像与显示空间同向同比例，det 坐标才可核实
            image = ocr_engine.extract_page_image(
                pdf_path, page_index, ocr_images_dir, render_dpi=render_dpi)
            page_result = client.send_page(image["path"], page_index,
                                          cancel_check=cancel_callback)
            if page_result.status != "ok":
                failed_pages.append(page_index)
                page_statuses[str(page_index)] = "failed"
                page_notes.setdefault(page_index, []).append(
                    f"云端识别失败：{page_result.error or '未返回原因'}")
                cloud_raw_pages.append({
                    "page_index": page_index, "status": "failed",
                    "error": page_result.error,
                    "image": {"path": image["path"], "width": image["width"],
                              "height": image["height"], "render_dpi": image.get("render_dpi")},
                })
                raw["pages"].append({"index": page_index, "kind": "cloud",
                                     "ocr": "failed", "error": page_result.error})
                continue
            blocks: list[Block] = []
            dets: list[list[float]] = []
            for block_info in parse_cloud_page(page_result.content):
                raw_bbox = block_info.get("bbox")
                det = coords.parse_det_values(raw_bbox) if raw_bbox else None
                if det is not None:
                    dets.append(list(det))
                blocks.append(Block(
                    type=block_info["type"], text=block_info["text"],
                    bbox=None, table=block_info["table"],
                    structure=block_info.get("structure"),
                    notes=list(block_info.get("notes") or []),
                    raw_bbox=list(det) if det is not None else None))
            if not blocks:
                blocks.append(Block(type="other", text="（云端返回空识别结果）",
                                    bbox=None, table=None))
                page_notes.setdefault(page_index, []).append(
                    "云端返回空识别结果（原始响应已保存，可离线复核）")
            # 坐标核实：det 网格 vs 图像像素；图像与页面长宽比必须一致
            geometry = page_geometry.get(page_index)
            check = coords.check_det_grid(
                dets, image_size=(image["width"], image["height"]),
                page_size=geometry)
            entry = check.as_dict()
            entry["image_size"] = [image["width"], image["height"]]
            entry["render_dpi"] = image.get("render_dpi")
            if check.verified and geometry is not None and not coords.aspect_matches(
                    image["width"], image["height"], geometry[0], geometry[1]):
                entry["status"] = "unverified"
                entry["space"] = None
                entry["reason"] = "识别图像与页面显示尺寸长宽比不一致（旋转/裁剪差异），坐标不可用"
                check.space = None
                check.status = "unverified"
            det_report[str(page_index)] = entry
            if check.verified and geometry is not None:
                for block in blocks:
                    if block.raw_bbox is None:
                        continue
                    block.bbox = coords.convert_page_bbox(
                        block.raw_bbox, check.space, geometry)
                    if block.bbox is not None:
                        block.raw_ref = f"coord:{check.space}"
                if not any(block.bbox for block in blocks):
                    page_notes.setdefault(page_index, []).append(
                        "云端坐标已核实但本页逐块换算失败，退回页级定位")
            cloud_pages[page_index] = blocks
            page_statuses[str(page_index)] = "ok"
            cloud_raw_pages.append({
                "page_index": page_index, "status": "ok",
                "content": page_result.content,
                "usage": page_result.usage, "request_id": page_result.request_id,
                "model": page_result.model, "elapsed_seconds": page_result.elapsed_seconds,
                "image": {"path": image["path"], "width": image["width"],
                          "height": image["height"], "render_dpi": image.get("render_dpi")},
            })
            raw["pages"].append({"index": page_index, "kind": "cloud", "ocr": "ok",
                                 "lines": len(blocks),
                                 "blocks_with_coords": sum(1 for b in blocks if b.bbox)})
        verified_pages = [p for p, info in det_report.items()
                          if info.get("status") == "verified"]
        coordinate_check["deepseek"] = {
            "status": "verified" if verified_pages else "unverified",
            "space": coords.SPACE_1000 if verified_pages else None,
            "pages": len(det_report),
            "pages_verified": len(verified_pages),
            "pages_detail": det_report,
            "render_dpi": render_dpi,
        }
        (run_dir / "ocr_raw.json").write_text(json.dumps({
            "engine": CLOUD_ENGINE_ID,
            "provider": PROVIDER_DEEPSEEK,
            "endpoint": client.endpoint(),
            "model": client.model_id,
            "render_dpi": render_dpi,
            "coordinate_check": coordinate_check["deepseek"],
            "pages": cloud_raw_pages,
        }, ensure_ascii=False, indent=1), encoding="utf-8")

    if document_error is None and engine == "mineru":
        # MinerU：整份 PDF 一次上传；超时后按 batch_id 查询，不自动重新提交
        client = cloud_client or MineruClient(cancel_check=cancel_callback)
        cloud_client_used = client
        consent_request = CloudConsentRequest(
            provider=PROVIDER_MINERU,
            endpoint=client.endpoint(),
            purpose="云端文档解析（版面/表格/文字，MinerU V4）",
            file_name=document["original_name"],
            file_sha256=document["sha256"],
            pages=tuple(requested),
            payload_summary=f"整份 PDF 文件（{document['original_name']}）上传至云端解析",
        )
        require_consent(consent_callback, consent_request)

        state_path = config.data_dir() / "mineru_state" / f"{document['sha256']}.json"
        try:
            mineru_result = client.parse_pdf(
                pdf_path, out_dir=run_dir / "mineru_out", state_path=state_path)
        except MineruError as exc:
            if exc.code == "CANCELLED":
                raise ParsingError("CANCELLED", exc.message) from exc
            document_error = f"{exc.code}: {exc.message}"
            if exc.batch_id:
                document_error += f"（batch_id={exc.batch_id}，可按该 ID 查询任务状态）"
            raw["mineru_error"] = document_error
            raw["batch_id"] = exc.batch_id
        else:
            layout_summary = mineru_result.get("layout_summary")
            check = _verify_mineru_coords(mineru_result, requested, page_geometry)
            coordinate_check["mineru"] = check.as_dict()
            page_sizes = _mineru_page_sizes(layout_summary, page_geometry, requested)
            pages_blocks = content_list_to_pages(
                mineru_result["content_list"], requested,
                layout_summary=layout_summary)
            empty_pages = set((layout_summary or {}).get("pages_without_blocks") or [])
            known_pages = set((layout_summary or {}).get("page_indexes") or [])
            for page_index in requested:
                blocks_data = pages_blocks.get(str(page_index)) or []
                if not blocks_data:
                    if layout_summary and page_index in empty_pages:
                        # 版面检测到该页但无文本块：真实空页，成功但无文字
                        page_statuses[str(page_index)] = "ok"
                        page_notes.setdefault(page_index, []).append(
                            "该页无文本块（云端版面检测为空页）")
                        raw["pages"].append({"index": page_index, "kind": "cloud",
                                             "ocr": "empty"})
                        continue
                    failed_pages.append(page_index)
                    page_statuses[str(page_index)] = "failed"
                    reason = ("云端结果未包含该页内容" if not known_pages
                              or page_index not in known_pages else
                              "云端结果中该页无可用内容")
                    page_notes.setdefault(page_index, []).append(reason)
                    raw["pages"].append({"index": page_index, "kind": "cloud",
                                         "ocr": "missing", "error": reason})
                    continue
                page_statuses[str(page_index)] = "ok"
                blocks: list[Block] = []
                for item in blocks_data:
                    raw_bbox = item.get("bbox")
                    block = Block(
                        type=item["type"], text=item["text"], bbox=None,
                        table=item["table"], structure=item.get("structure"),
                        notes=list(item.get("notes") or []),
                        merge_prev=bool(item.get("merge_prev")),
                        raw_bbox=list(raw_bbox) if isinstance(raw_bbox, list) else None)
                    if check.verified and block.raw_bbox is not None:
                        block.bbox = coords.convert_page_bbox(
                            block.raw_bbox, check.space, page_sizes[page_index])
                        if block.bbox is not None:
                            block.raw_ref = f"coord:{check.space}"
                    blocks.append(block)
                if all(not block.text.strip() for block in blocks):
                    page_notes.setdefault(page_index, []).append(
                        "该页仅识别到空内容块")
                cloud_pages[page_index] = blocks
                raw["pages"].append({
                    "index": page_index, "kind": "cloud", "ocr": "ok",
                    "lines": len(blocks),
                    "blocks_with_coords": sum(1 for b in blocks if b.bbox)})
            (run_dir / "ocr_raw.json").write_text(json.dumps({
                "engine": CLOUD_ENGINE_MINERU,
                "provider": PROVIDER_MINERU,
                "endpoint": client.endpoint(),
                "model_version": mineru_result.get("model_version"),
                "batch_id": mineru_result["batch_id"],
                "zip_path": mineru_result.get("zip_path"),
                "layout_path": mineru_result.get("layout_path"),
                "layout_summary": layout_summary,
                "coordinate_check": coordinate_check["mineru"],
                "content_list": mineru_result["content_list"],
                "full_md": mineru_result.get("full_md", ""),
                "blocks": {str(p): b for p, b in pages_blocks.items()},
            }, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 阶段三：按页序组装 IR（阅读顺序 = 页序 = 页内块序） ----
    content_check: dict = {}
    if document_error is None:
        pieces: list[tuple[int, Block]] = []
        empty_blocks = 0
        for page_index in requested:
            width_pt, height_pt = page_geometry[page_index]
            page_status = page_statuses.get(str(page_index), "failed")
            blocks: list[Block] = []
            if page_status == "ok":
                if page_index in native_nodes:
                    blocks = [
                        Block(type=node.type, text=node.text, bbox=node.bbox,
                              table=node.table)
                        for node in native_nodes[page_index]]
                    page_origin[page_index] = "native"
                elif page_index in cloud_pages:
                    blocks = cloud_pages[page_index]
                    page_origin[page_index] = "cloud"
                elif page_index in scan_indexes and ocr_result is not None:
                    page_result = next(p for p in ocr_result.pages
                                       if p.page_index == page_index)
                    for line in sorted(page_result.lines, key=_line_sort_key):
                        text = line.text.strip()
                        if not text:
                            continue
                        blocks.append(Block(
                            type="paragraph", text=text,
                            bbox=ocr_engine.normalize_poly(
                                line.poly, page_result.width, page_result.height)))
                    page_origin[page_index] = "ocr"
                if not blocks:
                    notes = page_notes.setdefault(page_index, [])
                    if not any("空" in note for note in notes):
                        notes.append("该页无可识别文字（源解析结果无文本块）")
                empty_here = sum(1 for block in blocks if not block.text.strip())
                empty_blocks += empty_here
            ir_pages.append(IRPage(index=page_index, width_pt=width_pt,
                                   height_pt=height_pt, status=page_status,
                                   text_origin=page_origin.get(page_index, "native"),
                                   notes=list(page_notes.get(page_index, []))))
            if page_status != "ok":
                continue
            pieces.extend((page_index, block) for block in blocks
                          if block.text.strip())
        content_check["empty_blocks"] = empty_blocks

        # 跨页续接（仅当上游显式标记 merge_prev、类型一致且上段未结束）
        groups = _merge_cross_page(pieces, page_notes)
        for group in groups:
            order += 1
            node_id = f"n-{order:04d}"
            text = _group_text(group)
            source_ids: list[str] = []
            multi = len(group) > 1
            for offset, (page_index, block) in enumerate(group):
                source_id = (f"s-{order:04d}-{offset + 1}" if multi
                             else f"s-{order:04d}")
                source_ids.append(source_id)
                ir_sources.append(IRSource(
                    id=source_id, node_id=node_id, page=page_index,
                    quote=block.text, bbox=block.bbox,
                    precision="block" if block.bbox is not None else "page_only",
                    raw_ref=block.raw_ref,
                ))
            ir_nodes.append(IRNode(
                id=node_id, type=group[0][1].type, order=order, parent_id=None,
                text=text, source_ids=source_ids,
            ))
            table_block = next((b for _, b in group if b.table is not None), None)
            if table_block is not None:
                ir_tables.append(_table_entry(table_block, node_id,
                                              source_ids[0], order))
        if cloud_pages:
            content_check["pages"] = _check_content_consistency(
                cloud_pages, ir_nodes, ir_sources, ir_pages)
            content_check["missing_blocks"] = sum(
                info["missing"] for info in content_check["pages"].values())

    ir_artifact_path: Path | None = None
    ir_dict_final: dict | None = None
    if document_error is None:
        ir_dict = {
            "schema_version": IR_SCHEMA_VERSION,
            "document_id": document_id,
            "parse_run_id": run_id,
            "pages": [p.model_dump() for p in ir_pages],
            "nodes": [n.model_dump() for n in ir_nodes],
            "sources": [s.model_dump() for s in ir_sources],
            "tables": ir_tables,
        }
        problems = validate_ir_dict(ir_dict)
        if problems:
            document_error = "IR 校验失败: " + "; ".join(problems[:5])
            raw["document_error"] = document_error
            raw["ir_validation_problems"] = problems
        else:
            ir_dict_final = ir_dict
            ir_artifact_path = run_dir / "ir.json"
            ir_artifact_path.write_text(
                json.dumps(ir_dict, ensure_ascii=False, indent=1), encoding="utf-8")

    raw["content_check"] = content_check
    raw["coordinate_check"] = coordinate_check
    raw_path = run_dir / "raw.json"
    raw_path.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 全文索引（阶段 2 · T3）：IR 节点写入 FTS5 ----
    if ir_dict_final is not None:
        from ocr_agent.search.fts import index_parse_run

        with db.session(db_file) as conn:
            index_parse_run(conn, document_id, run_id, ir_dict_final)

    # 运行状态由 IR 实际页状态推导：全部 ok 才 completed；
    # 含 ocr_pending/failed 页 → partial（绝不把部分成功标成完全成功）。
    page_status_list = [p.status for p in ir_pages]
    if document_error is not None:
        status = "failed"
    elif page_status_list and all(s == "ok" for s in page_status_list):
        status = "completed"
    else:
        status = "partial"

    engine_id = ENGINE_ID if engine == "local" else (
        CLOUD_ENGINE_ID if engine == "deepseek" else CLOUD_ENGINE_MINERU)
    engine_version = engine_version_base
    if engine == "local" and ocr_result is not None:
        engine_id = f"{ENGINE_ID}+ocr:{ocr_result.engine}"
        engine_version = f"{engine_version_base}+ocr:{ocr_result.engine_version}"
    if engine == "deepseek" and cloud_client_used is not None:
        engine_version = f"model:{cloud_client_used.model_id}@{cloud_client_used.api_base}"
    if engine == "mineru" and cloud_client_used is not None:
        engine_version = f"model:{cloud_client_used.model_version}"

    run = ParseRun(
        id=run_id,
        document_id=document_id,
        engine=engine_id,
        engine_version=engine_version,
        config_hash=config_hash,
        requested_pages=requested,
        status=status,
        page_statuses=page_statuses,
        failed_pages=failed_pages,
        raw_artifact=str(raw_path),
        ir_artifact=str(ir_artifact_path) if ir_artifact_path else None,
        created_at=db.now_iso(),
        error=document_error or ocr_note,
    )
    with db.session(db_file) as conn:
        db.insert_parse_run(
            conn,
            run_id=run.id,
            document_id=run.document_id,
            engine=run.engine,
            engine_version=run.engine_version,
            config_hash=run.config_hash,
            requested_pages=run.requested_pages,
            status=run.status,
            failed_pages=run.failed_pages,
            raw_artifact=run.raw_artifact,
            ir_artifact=run.ir_artifact,
            created_at=run.created_at,
        )
    return run


def run_engine_matches(run_engine: str, request_engine: str) -> bool:
    """判断一次解析运行的引擎是否与请求引擎同源（local 变体含 +ocr 后缀）。

    请求引擎使用别名 local/deepseek/mineru；运行记录使用完整引擎 ID
    （如 pymupdf-text+ocr:paddleocr / deepseek-ocr-cloud / mineru-cloud）。
    """
    expected = {
        "local": ENGINE_ID,
        "deepseek": CLOUD_ENGINE_ID,
        "mineru": CLOUD_ENGINE_MINERU,
    }.get(request_engine)
    if expected is None:
        return False
    return str(run_engine).split("+", 1)[0] == expected


def parse_result_payload(run_id: str, *, error: str | None = None,
                         strict_ir: bool = False) -> dict:
    """从持久产物构造与 parse 任务 result 同形状的载荷（Worker 摘要与
    API 文档自动加载共用，避免两处拼装逻辑漂移）。

    - 页状态与逐页预览来自 IR；``strict_ir=False``（Worker 默认）在 IR
      缺失/校验失败时如实降级为基础信息（``summary_error`` 记录原因）；
      ``strict_ir=True``（API 自动加载回退循环）则抛出 ParsingError，
      让调用方跳过坏记录尝试更早的有效解析；
    - ``error`` 由调用方提供（Worker 传入运行错误；API 自动加载传 None）。
    """
    with db.session(config.db_path()) as conn:
        record = db.get_parse_run(conn, run_id)
    if record is None:
        raise ParsingError("PARSE_RUN_NOT_FOUND", f"解析运行不存在: {run_id}")
    result: dict = {
        "type": "parse",
        "document_id": record["document_id"],
        "parse_run_id": record["id"],
        "parse_status": record["status"],
        "engine": record["engine"],
        "engine_version": record["engine_version"],
        "page_statuses": {},
        "failed_pages": record["failed_pages"],
        "error": error,
    }
    try:
        ir = load_ir(run_id)
    except ParsingError as exc:
        if strict_ir:
            raise
        result["summary_error"] = f"{type(exc).__name__}: {exc}"
        return result
    sources_by_id = {s.id: s for s in ir.sources}
    tables_by_node = {t.node_id: t for t in ir.tables}
    result["page_statuses"] = {str(p.index): p.status for p in ir.pages}
    pages_preview = {}
    for page in ir.pages:
        page_nodes = [n for n in ir.nodes
                      if sources_by_id[n.source_ids[0]].page == page.index]
        blocks = []
        for node in page_nodes:
            first_source = sources_by_id[node.source_ids[0]]
            table = tables_by_node.get(node.id)
            blocks.append({
                "type": node.type,
                "text": node.text,
                "node_id": node.id,
                # 只有已核实的坐标才会出现在这里；缺失即页面级定位
                "bbox": list(first_source.bbox) if first_source.bbox else None,
                "precision": first_source.precision,
                "pages": sorted({sources_by_id[sid].page for sid in node.source_ids}),
                "table": table.model_dump() if table is not None else None,
                "table_structure": table.structure if table is not None else None,
                "table_notes": list(table.notes) if table is not None else [],
            })
        pages_preview[str(page.index)] = {
            "status": page.status,
            "text_origin": page.text_origin,
            "notes": list(page.notes),
            "nodes": len(page_nodes),
            "empty": not page_nodes,
            "text": "\n".join(n.text for n in page_nodes),
            "blocks": blocks,
        }
    result["pages"] = pages_preview
    result["tables"] = [t.model_dump() for t in ir.tables]
    result["quality"] = _quality_summary(ir, record)
    return result


def _quality_summary(ir: DocumentIR, record: dict) -> dict:
    """解析质量摘要（供界面显示"坐标是否可定位、哪些页/表有问题"）。"""
    raw = _load_raw_artifact(record)
    coordinate = raw.get("coordinate_check") or {}
    content = raw.get("content_check") or {}
    engine_key = next((key for key in ("mineru", "deepseek")
                       if key in coordinate), None)
    coord_info = coordinate.get(engine_key) if engine_key else None
    pages_with_notes = [page.index for page in ir.pages if page.notes]
    tables_with_notes = [table.id for table in ir.tables if table.notes]
    tables_partial = [table.id for table in ir.tables
                      if table.structure != "verified"]
    return {
        "coordinate": {
            "status": (coord_info or {}).get("status", "unverified"),
            "space": (coord_info or {}).get("space"),
            "reason": (coord_info or {}).get("reason", "该引擎未提供可核实坐标"),
            "pages_verified": (coord_info or {}).get("pages_verified"),
            "pages": (coord_info or {}).get("pages"),
        },
        "pages_with_notes": pages_with_notes,
        "tables_with_notes": tables_with_notes,
        "tables_partial": tables_partial,
        "missing_blocks": content.get("missing_blocks", 0),
        "empty_blocks": content.get("empty_blocks", 0),
        "multi_source_nodes": sum(1 for node in ir.nodes if len(node.source_ids) > 1),
    }


def _load_raw_artifact(record: dict) -> dict:
    path = record.get("raw_artifact")
    if not path:
        return {}
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def load_ir(parse_run_id: str) -> DocumentIR:
    """校验并加载一次解析运行的 DocumentIR。"""
    with db.session(config.db_path()) as conn:
        record = db.get_parse_run(conn, parse_run_id)
    if record is None:
        raise ParsingError("PARSE_RUN_NOT_FOUND", f"解析运行不存在: {parse_run_id}")
    if not record.get("ir_artifact"):
        raise ParsingError(
            "IR_NOT_AVAILABLE",
            f"解析运行 {parse_run_id} 没有 IR 产物（状态 {record.get('status')}）",
        )
    ir_path = Path(record["ir_artifact"])
    if not ir_path.is_file():
        raise ParsingError("IR_ARTIFACT_MISSING", f"IR 产物文件缺失: {ir_path}")
    ir_dict = json.loads(ir_path.read_text(encoding="utf-8"))
    problems = validate_ir_dict(ir_dict)
    if problems:
        raise ParsingError("IR_INVALID", "; ".join(problems[:5]))
    return DocumentIR.model_validate(ir_dict)
