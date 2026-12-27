"""从真实页面图像恢复表格单元格矩形（任务包5 收尾）。

上游 MinerU / DeepSeek-OCR 产物只保留整表 bbox，单元格没有坐标。这里不改
IR 结构、不重新开发 OCR：用 PDF 阅读器同一套 pypdfium2 渲染页面，在**已核实
的整表框内**检测真实表格网格线，得到行/列边界，再按 row/col/span 还原每个
单元格的 0–1 归一化矩形。

- 边界来自可见网格线（长连续线段），不是按整表宽高平均分格；
- row_span / col_span 直接跨多个边界，重复数字与多行文字不影响位置；
- 检测不到与 rows/columns 相符的边界时返回空字典，调用方必须降级为页级
  定位，不把整表高亮冒充单元格。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pypdfium2 as pdfium

_GRAY_THRESHOLDS = (190, 210, 225)
_SCORE_THRESHOLDS = (0.25, 0.30, 0.35, 0.40, 0.45)
_RENDER_WIDTH = 1200.0


def _clusters(score: np.ndarray, threshold: float, gap: int = 4) -> list[float]:
    """把连续高分位置聚成一条线，返回中心坐标。"""
    positions = np.flatnonzero(score >= threshold)
    groups: list[list[int]] = []
    for index in positions:
        if not groups or index - groups[-1][-1] > gap:
            groups.append([int(index)])
        else:
            groups[-1].append(int(index))
    return [(group[0] + group[-1]) / 2.0 for group in groups]


def _long_run_score(mask: np.ndarray, *, min_run: int = 40) -> np.ndarray:
    """每行（mask 按行）中长度 >= min_run 的连续暗像素占比。

    表格线是长连续线段；正文文字行由短笔画组成，得分明显更低。
    """
    padded = np.concatenate(
        [np.zeros((mask.shape[0], 1), bool), mask,
         np.zeros((mask.shape[0], 1), bool)], axis=1)
    diff = np.diff(padded.astype(np.int8), axis=1)
    starts = np.argwhere(diff == 1)
    ends = np.argwhere(diff == -1)
    scores = np.zeros(mask.shape[0], dtype=float)
    for (row, start), (other_row, end) in zip(starts, ends):
        if row == other_row and end - start >= min_run:
            scores[row] += end - start
    return scores / max(1, mask.shape[1])


def _render_gray(page, width_pt: float) -> np.ndarray:
    """用与 PDF 预览一致的 pypdfium2 渲染页面，返回灰度数组。"""
    scale = _RENDER_WIDTH / max(1.0, float(width_pt))
    bitmap = page.render(scale=scale)
    mode = str(getattr(bitmap, "mode", "BGR")).upper()
    channels = 4 if mode in ("BGRA", "BGRX", "RGBA") else 3
    buffer = np.frombuffer(bitmap.buffer, dtype=np.uint8)
    if bitmap.stride != bitmap.width * channels:
        buffer = buffer.reshape(bitmap.height, bitmap.stride)[
            :, : bitmap.width * channels]
    pixels = buffer.reshape(bitmap.height, bitmap.width, channels)
    return pixels[:, :, :3].mean(axis=2)


def _boundaries(gray: np.ndarray, rows: int, columns: int
                ) -> tuple[list[float], list[float]] | None:
    height, width = gray.shape
    for gray_threshold in _GRAY_THRESHOLDS:
        dark = gray < gray_threshold
        row_score = dark.mean(axis=1)
        col_score = dark.mean(axis=0)
        row_long = _long_run_score(dark)
        col_long = _long_run_score(dark.T)
        for score_threshold in _SCORE_THRESHOLDS:
            horizontal = [line for line in _clusters(row_score, score_threshold)
                          if row_long[int(line)] >= 0.35]
            vertical = [line for line in _clusters(col_score, score_threshold)
                        if col_long[int(line)] >= 0.22]
            # 最后一条底边有时与注释文字混在一起：用已核实表框底边补齐，
            # 其余行边界全部来自检测到的长线段（不是平均切分）。
            if len(horizontal) == rows and height - 1 - horizontal[-1] > 0.02 * height:
                horizontal = horizontal + [float(height - 1)]
            if len(horizontal) == rows + 1 and len(vertical) == columns + 1:
                return horizontal, vertical
    return None


def recover_cell_bboxes(pdf_path: str | Path, page_index: int,
                        table_bbox: Any, table: dict
                        ) -> dict[str, list[float]]:
    """返回 ``{"row:col": [x0,y0,x1,y1]}``（0–1 归一化显示坐标）。

    检测失败、PDF 打不开、整表 bbox 不可信时返回空字典。
    """
    try:
        x0, y0, x1, y1 = (float(value) for value in table_bbox)
    except (TypeError, ValueError):
        return {}
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        return {}
    rows = int(table.get("rows") or 0)
    columns = int(table.get("columns") or 0)
    if rows < 1 or columns < 1:
        return {}
    path = Path(pdf_path)
    if not path.exists():
        return {}
    try:
        with pdfium.PdfDocument(str(path)) as pdf:
            if not 0 <= int(page_index) < len(pdf):
                return {}
            page = pdf[int(page_index)]
            width_pt, _height_pt = page.get_size()
            gray = _render_gray(page, width_pt)
    except Exception:
        return {}
    height, width = gray.shape
    left = max(0, int(x0 * width))
    top = max(0, int(y0 * height))
    right = min(width, max(left + 2, int(x1 * width)))
    bottom = min(height, max(top + 2, int(y1 * height)))
    crop = gray[top:bottom, left:right]
    if crop.size == 0:
        return {}
    found = _boundaries(crop, rows, columns)
    if found is None:
        return {}
    horizontal, vertical = found
    crop_h = float(crop.shape[0])
    crop_w = float(crop.shape[1])

    def norm_x(position: float) -> float:
        return min(1.0, max(0.0, x0 + position / crop_w * (x1 - x0)))

    def norm_y(position: float) -> float:
        return min(1.0, max(0.0, y0 + position / crop_h * (y1 - y0)))

    result: dict[str, list[float]] = {}
    for cell in table.get("cells") or []:
        try:
            row = int(cell.get("row", -1))
            col = int(cell.get("col", -1))
            row_span = max(1, int(cell.get("row_span", 1)))
            col_span = max(1, int(cell.get("col_span", 1)))
        except (TypeError, ValueError):
            continue
        if not (0 <= row < len(horizontal) - 1 and 0 <= col < len(vertical) - 1):
            continue
        end_row = min(row + row_span, len(horizontal) - 1)
        end_col = min(col + col_span, len(vertical) - 1)
        bbox = [norm_x(vertical[col]), norm_y(horizontal[row]),
                norm_x(vertical[end_col]), norm_y(horizontal[end_row])]
        if bbox[0] < bbox[2] and bbox[1] < bbox[3]:
            result[f"{row}:{col}"] = [round(value, 5) for value in bbox]
    return result
