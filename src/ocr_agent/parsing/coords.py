"""解析坐标语义核实与归一化（任务包2 · T2-03）。

## 一、离线核实的坐标语义（证据见 outputs/t2_baseline/coords.json）
- **MinerU content_list**：``bbox`` 为页面框的 **0–1000 归一化整数网格**
  （x 除以页宽、y 除以页高后各自 ×1000）。与 ``layout.json`` 中
  ``page_size`` 单位坐标可互相还原：本机 12 页扫描合同 112 个条目中
  111 项在 2.5 单位内吻合（1 项为落在页外的 aside_text）。
- **MinerU layout.json**：``bbox`` 为引擎自身页面单位（page_size）坐标，
  ``page_size`` 与 PDF 页面尺寸同量级（该样本直接用 PDF pt）。
- **DeepSeek-OCR**：``<|det|>[[x1,y1,x2,y2]]<|/det|>`` 为 0–1000 归一化
  整数网格；3 份文档共 219 个标记全部落在 0–998，且对 3507×2480 的输入
  图像仍不超过 1000 —— 与"图像像素坐标"假设不符。

## 二、原则：按数据打分选择坐标系，不假设语义
1. 候选空间：``normalized_1000``（0–1000 网格）与 ``page_units``（引擎页面单位）；
2. 逐项尝试换算为 0–1 归一化，越界/零面积即非法；
3. 有 layout 时把候选结果还原到页面单位与 layout 框比对，吻合率最高且
   ≥ 阈值者才是唯一答案；
4. 无 layout 时，只有"唯一合法候选"或"另一候选明显不成立（越界/覆盖不足）"
   才判为 verified；
5. 任何不确定情形一律 ``unverified`` —— 调用方必须保持 ``page_only``，
   绝不输出未经验证的坐标（禁止把原始 bbox 直接当 PDF 页面坐标）。

## 三、页面几何
- ``get_text()`` 返回的是**未旋转**的裁剪框相对坐标；
- 阅读器（以及 pdfium 渲染、云端渲染图）呈现的是**旋转 + 裁剪后**的显示坐标；
- 两者用 ``page.rotation_matrix`` 换算，本模块统一以显示坐标（左上原点、
  0–1）为 IR 与 GUI 的唯一坐标系。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import pymupdf

GRID = 1000.0
SPACE_1000 = "normalized_1000"
SPACE_PAGE = "page_units"
SPACE_NAMES = (SPACE_1000, SPACE_PAGE)

LAYOUT_TOLERANCE = 2.5          # 与 layout 框比对的容差（页面单位）
MIN_LAYOUT_MATCH_RATIO = 0.9    # layout 吻合率下限
MIN_COVERAGE = 0.6              # 无 layout 时的覆盖度下限（防"像素坐标"误判）
MIN_ITEMS_FOR_COVERAGE = 3      # 覆盖度推断所需最少条目数（单块不足以定论）
ASPECT_TOLERANCE = 0.02         # 页面/图像长宽比容差（2%）


# ---------------------------------------------------------------------------
# 页面几何（旋转 / 裁剪）


@dataclass(frozen=True)
class PageGeometry:
    """一页的显示空间几何（旋转与裁剪已应用）。"""

    index: int
    width_pt: float
    height_pt: float
    rotation: int
    cropbox: tuple[float, float, float, float]
    mediabox: tuple[float, float, float, float]

    @property
    def rotated(self) -> bool:
        return self.rotation % 360 != 0

    def as_dict(self) -> dict:
        return {"index": self.index, "width_pt": self.width_pt,
                "height_pt": self.height_pt, "rotation": self.rotation,
                "cropbox": list(self.cropbox), "mediabox": list(self.mediabox)}


def read_page_geometry(pdf_path: str | Path,
                       page_indexes: Iterable[int] | None = None
                       ) -> dict[int, PageGeometry]:
    """读取指定页的显示空间几何（尺寸、旋转、裁剪框）。"""
    wanted = None if page_indexes is None else set(int(i) for i in page_indexes)
    geometry: dict[int, PageGeometry] = {}
    with pymupdf.open(str(pdf_path)) as pdf:
        for index in range(pdf.page_count):
            if wanted is not None and index not in wanted:
                continue
            page = pdf[index]
            rect = page.rect
            geometry[index] = PageGeometry(
                index=index,
                width_pt=round(float(rect.width), 3),
                height_pt=round(float(rect.height), 3),
                rotation=int(page.rotation) % 360,
                cropbox=tuple(round(float(v), 3) for v in page.cropbox),
                mediabox=tuple(round(float(v), 3) for v in page.mediabox),
            )
    return geometry


def pdf_rect_to_display(page: pymupdf.Page,
                        rect: Sequence[float]) -> tuple[float, float, float, float]:
    """未旋转矩形 → 显示空间矩形（旋转页必须换算，否则坐标整体错位）。"""
    value = pymupdf.Rect(*[float(v) for v in rect])
    if int(page.rotation) % 360:
        value = value * page.rotation_matrix
    return (float(value.x0), float(value.y0), float(value.x1), float(value.y1))


def normalize_rect(rect: Sequence[float], width: float,
                   height: float) -> tuple[float, float, float, float] | None:
    """页面单位矩形 → 0–1 归一化；越界/零面积返回 None（不裁剪伪造）。"""
    if width <= 0 or height <= 0:
        return None
    try:
        x0, y0, x1, y1 = (float(v) for v in rect)
    except (TypeError, ValueError):
        return None
    values = (x0 / width, y0 / height, x1 / width, y1 / height)
    if not all(-1e-6 <= v <= 1 + 1e-6 for v in values):
        return None
    x0, y0, x1, y1 = (min(1.0, max(0.0, v)) for v in values)
    if not (x0 < x1 and y0 < y1):
        return None
    return (x0, y0, x1, y1)


def aspect_matches(width_a: float, height_a: float,
                   width_b: float, height_b: float,
                   tolerance: float = ASPECT_TOLERANCE) -> bool:
    """两个框的长宽比是否一致（识别图像与页面必须同向，否则坐标不可用）。"""
    if min(width_a, height_a, width_b, height_b) <= 0:
        return False
    ratio_a = width_a / height_a
    ratio_b = width_b / height_b
    return abs(ratio_a - ratio_b) / ratio_b <= tolerance


# ---------------------------------------------------------------------------
# 坐标空间核实结果


@dataclass
class CoordCheck:
    """一次坐标核实的结论（可 JSON 化写入原始产物，供追溯）。"""

    status: str                        # verified | unverified
    space: str | None = None
    items: int = 0
    in_bounds: int = 0
    layout_checked: int = 0
    layout_matched: int = 0
    reason: str = ""
    candidates: dict = field(default_factory=dict)

    @property
    def verified(self) -> bool:
        return self.status == "verified" and self.space is not None

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "space": self.space,
            "items": self.items,
            "in_bounds": self.in_bounds,
            "layout_checked": self.layout_checked,
            "layout_matched": self.layout_matched,
            "reason": self.reason,
            "candidates": self.candidates,
        }


def _units_for(space: str, page_size: tuple[float, float]) -> tuple[float, float]:
    if space == SPACE_1000:
        return (GRID, GRID)
    return (float(page_size[0]), float(page_size[1]))


def _match_layout(normalized: tuple[float, float, float, float],
                  page_size: tuple[float, float],
                  layout_boxes: Sequence[Sequence[float]],
                  tolerance: float) -> bool:
    x0, y0, x1, y1 = normalized
    width, height = page_size
    target = (x0 * width, y0 * height, x1 * width, y1 * height)
    for box in layout_boxes:
        try:
            values = [float(v) for v in box]
        except (TypeError, ValueError):
            continue
        if len(values) != 4:
            continue
        if all(abs(a - b) <= tolerance for a, b in zip(target, values)):
            return True
    return False


def check_bbox_space(items: Sequence[tuple[int, Sequence[float]]],
                     page_sizes: dict[int, tuple[float, float]],
                     layout_boxes: dict[int, list[Sequence[float]]] | None = None,
                     *,
                     tolerance: float = LAYOUT_TOLERANCE,
                     min_layout_ratio: float = MIN_LAYOUT_MATCH_RATIO,
                     min_coverage: float = MIN_COVERAGE) -> CoordCheck:
    """核实一批原始 bbox 属于哪种坐标空间。

    ``items``：[(页索引, 原始 bbox 4 元素)]；``page_sizes``：{页索引: (宽, 高)}
    为引擎报告的页面单位（layout.page_size；缺失时可传 PDF 页面尺寸）；
    ``layout_boxes``：{页索引: [页面单位 bbox]}，提供时用于还原比对。

    只有全部条目合法、且能唯一确定空间时才返回 verified。
    """
    usable = [(page, box) for page, box in items
              if page in page_sizes and isinstance(box, (list, tuple)) and len(box) == 4]
    if not usable:
        return CoordCheck(status="unverified", reason="没有可核实的 bbox 条目")

    stats: dict[str, dict] = {}
    normalized_by_space: dict[str, list[tuple[int, tuple]]] = {}
    for space in SPACE_NAMES:
        valid: list[tuple[int, tuple]] = []
        for page, box in usable:
            width, height = _units_for(space, page_sizes[page])
            normalized = normalize_rect(box, width, height)
            if normalized is not None:
                valid.append((page, normalized))
        checked = matched = 0
        if layout_boxes:
            for page, normalized in valid:
                boxes = layout_boxes.get(page) or []
                if not boxes:
                    continue
                checked += 1
                if _match_layout(normalized, page_sizes[page], boxes, tolerance):
                    matched += 1
        norm_x1 = max((v[1][2] for v in valid), default=0.0)
        norm_y1 = max((v[1][3] for v in valid), default=0.0)
        stats[space] = {
            "items": len(usable),
            "valid": len(valid),
            "valid_ratio": round(len(valid) / len(usable), 4),
            "layout_checked": checked,
            "layout_matched": matched,
            "layout_ratio": round(matched / checked, 4) if checked else None,
            "max_x1": round(norm_x1, 4),
            "max_y1": round(norm_y1, 4),
        }
        normalized_by_space[space] = valid

    full_valid = [space for space, info in stats.items() if info["valid"] == info["items"]]
    if not full_valid:
        return CoordCheck(status="unverified", items=len(usable),
                          reason="所有候选坐标空间均存在越界/零面积条目",
                          candidates=stats)

    layout_checked = max(stats[space]["layout_checked"] for space in full_valid)
    layout_matched = max(stats[space]["layout_matched"] for space in full_valid)

    if layout_checked:
        ranked = sorted(full_valid,
                        key=lambda s: stats[s]["layout_ratio"] or 0.0, reverse=True)
        best = ranked[0]
        best_ratio = stats[best]["layout_ratio"] or 0.0
        second = stats[ranked[1]]["layout_ratio"] if len(ranked) > 1 else -1.0
        if best_ratio < min_layout_ratio:
            return CoordCheck(
                status="unverified", items=len(usable), in_bounds=stats[best]["valid"],
                layout_checked=layout_checked, layout_matched=layout_matched,
                reason=f"与 layout 框吻合率仅 {best_ratio:.2f}（< {min_layout_ratio}）",
                candidates=stats)
        if second is not None and second >= min_layout_ratio:
            return CoordCheck(
                status="unverified", items=len(usable), in_bounds=stats[best]["valid"],
                layout_checked=layout_checked, layout_matched=layout_matched,
                reason="两个候选坐标空间都与 layout 吻合，无法唯一确定",
                candidates=stats)
        return CoordCheck(status="verified", space=best, items=len(usable),
                          in_bounds=stats[best]["valid"],
                          layout_checked=layout_checked, layout_matched=layout_matched,
                          reason=(f"全部条目合法，且 {best_ratio:.0%} 可还原到 layout 框"
                                  f"（容差 {tolerance}）"),
                          candidates=stats)

    # 无 layout：唯一合法 → 采用；否则要求"覆盖度"能排除另一假设
    if len(full_valid) == 1:
        space = full_valid[0]
        return CoordCheck(status="verified", space=space, items=len(usable),
                          in_bounds=stats[space]["valid"],
                          reason="唯一合法候选坐标空间（另一候选存在越界条目）",
                          candidates=stats)

    # 覆盖度推断需要足够的样本量，否则单块文本无法支撑结论 → 判为无法确定
    plausible = [space for space in full_valid
                 if len(usable) >= MIN_ITEMS_FOR_COVERAGE
                 and stats[space]["max_x1"] >= min_coverage
                 and stats[space]["max_y1"] >= min_coverage]
    if len(plausible) == 1:
        space = plausible[0]
        return CoordCheck(status="verified", space=space, items=len(usable),
                          in_bounds=stats[space]["valid"],
                          reason="两个候选都合法，但另一候选覆盖度不足以解释页面内容",
                          candidates=stats)
    return CoordCheck(status="unverified", items=len(usable),
                      in_bounds=max(stats[s]["valid"] for s in full_valid),
                      reason="候选坐标空间无法唯一确定（无 layout 可对照）",
                      candidates=stats)


def convert_page_bbox(bbox: Sequence[float], space: str,
                      page_size: tuple[float, float]
                      ) -> tuple[float, float, float, float] | None:
    """按已核实的空间把原始 bbox 转成 0–1 归一化（失败返回 None）。"""
    width, height = _units_for(space, page_size)
    return normalize_rect(bbox, width, height)


# ---------------------------------------------------------------------------
# DeepSeek-OCR 的 <|det|> 网格


def parse_det_values(raw) -> tuple[float, float, float, float] | None:
    """det 原始值 → 4 个数字（形态非法返回 None）。"""
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        values = raw
    else:
        return None
    try:
        numbers = tuple(float(v) for v in values)
    except (TypeError, ValueError):
        return None
    if not (numbers[0] < numbers[2] and numbers[1] < numbers[3]):
        return None
    return numbers  # type: ignore[return-value]


def check_det_grid(dets: Sequence[Sequence[float]],
                   image_size: tuple[float, float] | None = None,
                   page_size: tuple[float, float] | None = None,
                   *, min_coverage: float = MIN_COVERAGE) -> CoordCheck:
    """核实 det 是否构成 0–1000 归一化网格。

    判别依据（缺一不可）：
    1. 每个 det 都是合法矩形且全部坐标落在 0–1000；
    2. 若发送图像尺寸已知，则"图像像素坐标"假设必须被排除：任一坐标
       超过图像短边，或在该假设下页面覆盖度不足以解释正文（正文必然
       触及页面下部/右侧）；
    3. 若页面尺寸已知，则任一座标超过页面尺寸时可直接判定为 0–1000 网格
       （页面单位假设不成立）。
    """
    items = [parse_det_values(det) for det in dets]
    valid = [item for item in items if item is not None]
    stats: dict[str, dict] = {
        SPACE_1000: {"items": len(items), "valid": len(valid)},
    }
    if not items or len(valid) != len(items):
        return CoordCheck(status="unverified", items=len(items),
                          in_bounds=len(valid),
                          reason="det 存在形态非法（非 4 元素/零面积）的条目",
                          candidates=stats)
    if any(v < 0 or v > GRID for item in valid for v in item):
        return CoordCheck(status="unverified", items=len(items),
                          in_bounds=len(valid),
                          reason="det 取值超出 0–1000，不能按 0–1000 网格解释",
                          candidates=stats)

    norm = [(item[0] / GRID, item[1] / GRID, item[2] / GRID, item[3] / GRID)
            for item in valid]
    max_x1 = max(v[2] for v in norm)
    max_y1 = max(v[3] for v in norm)
    stats[SPACE_1000].update(valid_ratio=1.0, max_x1=round(max_x1, 4),
                             max_y1=round(max_y1, 4))

    decisive = False
    reason = ""
    if page_size and (max(max(v[2] for v in valid), max(v[3] for v in valid))
                      > max(page_size)):
        decisive = True
        reason = "存在超过页面尺寸的取值，页面单位假设不成立"
    if not decisive and image_size:
        image_w, image_h = float(image_size[0]), float(image_size[1])
        if max(max(v[2] for v in valid), max(v[3] for v in valid)) > min(image_w, image_h):
            decisive = True
            reason = "存在超过图像短边的取值，图像像素坐标假设不成立"
        elif image_w > GRID and image_h > GRID:
            # 图像远大于 1000：若按像素解释，正文只能落在左上角一小块
            pixel_x1 = max(v[2] for v in valid) / image_w
            pixel_y1 = max(v[3] for v in valid) / image_h
            if (pixel_x1 < min_coverage or pixel_y1 < min_coverage) \
                    and max_x1 >= min_coverage and max_y1 >= min_coverage:
                decisive = True
                reason = ("按图像像素解释时覆盖度仅 "
                          f"({pixel_x1:.2f}, {pixel_y1:.2f})，不足以解释正文")
    if not decisive:
        return CoordCheck(
            status="unverified", items=len(items), in_bounds=len(valid),
            reason="全部 det 在 0–1000 内，但无法排除其他解释（图像/页面尺寸未知或内容过窄）",
            candidates=stats)
    stats[SPACE_1000]["decisive_evidence"] = reason
    return CoordCheck(status="verified", space=SPACE_1000, items=len(items),
                      in_bounds=len(valid),
                      reason=f"全部 det 在 0–1000 内；{reason}",
                      candidates=stats)


def det_to_normalized(det: Sequence[float]
                      ) -> tuple[float, float, float, float] | None:
    """0–1000 det → 0–1 归一化。"""
    return normalize_rect(det, GRID, GRID)
