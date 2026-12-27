"""PDF 预览控件（pypdfium2 渲染 → QImage）。

选型说明（如实记录）：提示词优先建议 PySide6 QtPdf，但本机 PySide6 6.12.0
的 essentials / addons 两个 wheel 均不含 QtPdf/QtPdfWidgets 模块（已实测确认），
故采用 pypdfium2 渲染方案（BSD/Apache-2.0 双许可，约 3MB）。旧项目
gui/pdf_preview.py 使用同一依赖，此处仅参考其依赖模式，未复制其代码。

缩放模型（任务包2 定向修复）：
- 显示系数 = 逻辑像素 / PDF 点（pt）；位图按 显示系数 × devicePixelRatio 渲染，
  再设置 pixmap 的 devicePixelRatio，保证高分屏清晰且"看到的尺寸"可精确控制；
- **适合整页**：显示系数 = min((视口宽-边距)/页宽, (视口高-边距)/页高)，整页完整可见，
  不裁切、不产生水平偏移；窗口/分割条尺寸变化时自动重算；
- **适合宽度**：按视口宽度铺满，纵向滚动；
- 手动百分比：相对统一 100% 基准（96 DPI）缩放，50% 与 100% 严格 0.5 比例。
"""

from __future__ import annotations

import math
from pathlib import Path

import pypdfium2 as pdfium
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QSizePolicy,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

# 100% 缩放基准 = 96 DPI（主流 PDF 阅读器约定）：1 pt → 4/3 逻辑像素。
# 此前为 2.0（≈144 DPI），导致 50%/100% 的页面远大于视口（用户报告
# "50% 仍巨大"）；基准统一后 50% 与 100% 仍是严格 0.5 比例。
RENDER_BASE_SCALE = 96.0 / 72.0
MIN_RENDER_SCALE = 1.0   # 位图最低渲染密度（再小就发虚）
MAX_PIXELS = 4200        # 单边最大像素，避免超大页面吃内存
FIT_PADDING = 10         # 「适合整页」时视口内边距（逻辑像素）
HIGHLIGHT_COLOR = QColor(255, 213, 0, 96)  # 检索命中高亮（半透明黄）

ZOOM_FIT_PAGE = "适合整页"
ZOOM_FIT_WIDTH = "适合宽度"
ZOOM_CHOICES = [ZOOM_FIT_PAGE, ZOOM_FIT_WIDTH, "50%", "75%", "100%", "150%", "200%"]

# pdfium 位图模式 → QImage 格式（小端字节序）
_MODE_TO_QFORMAT = {
    "BGRA": QImage.Format.Format_ARGB32,
    "BGRX": QImage.Format.Format_ARGB32,  # 第 4 字节忽略
    "RGBA": QImage.Format.Format_RGBA8888,
    "BGR": QImage.Format.Format_BGR888,
    "RGB": QImage.Format.Format_RGB888,
}


class PdfPreview(QWidget):
    """页面预览：翻页、缩放（适合整页/适合宽度/百分比）；打不开时给出可读提示。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pdf: pdfium.PdfDocument | None = None
        self._path: Path | None = None
        self._zoom = 1.0
        self._fit_mode: str | None = ZOOM_FIT_PAGE  # None = 手动百分比
        self._last_viewport: tuple[int, int] = (0, 0)
        self._render_guard = False
        # 检索命中高亮：(0 起页索引, 归一化 bbox 0-1)；坐标不可信时不绘制
        self._highlight: tuple[int, tuple[float, float, float, float]] | None = None

        self.info_label = QLabel("未打开文档")
        # 长文件名可截断：不把工具条最小宽顶大（杜绝残余撑宽）
        self.info_label.setSizePolicy(QSizePolicy.Policy.Ignored,
                                      QSizePolicy.Policy.Preferred)
        self.page_spin = QSpinBox()
        self.page_spin.setRange(1, 1)
        self.total_label = QLabel("/ 0")
        self.zoom_combo = QComboBox()
        self.zoom_combo.addItems(ZOOM_CHOICES)
        self.zoom_combo.setCurrentText(ZOOM_FIT_PAGE)
        prev_btn = QPushButton("上一页")
        next_btn = QPushButton("下一页")
        prev_btn.clicked.connect(lambda: self._step_page(-1))
        next_btn.clicked.connect(lambda: self._step_page(1))
        self.page_spin.valueChanged.connect(lambda _: self._render())
        self.zoom_combo.currentTextChanged.connect(self._on_zoom_changed)

        bar = QHBoxLayout()
        bar.addWidget(self.info_label, 1)
        bar.addWidget(prev_btn)
        bar.addWidget(self.page_spin)
        bar.addWidget(self.total_label)
        bar.addWidget(next_btn)
        bar.addWidget(QLabel("缩放"))
        bar.addWidget(self.zoom_combo)

        self.image_label = QLabel("导入 PDF 后可在此预览")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setFixedSize(320, 400)
        self.image_label.setStyleSheet("background: #303030; color: #cccccc;")
        self.scroll = QScrollArea()
        self.scroll.setWidget(self.image_label)
        # 关键：不能开 widgetResizable —— 开启后 QScrollArea 会把子控件强制拉成
        # 视口大小，超出视口的页面位图会被裁掉且不出现滚动条（用户验收问题一）。
        # 这里由渲染逻辑显式设置页面控件尺寸，比视口大时自然出现滚动条。
        self.scroll.setWidgetResizable(False)
        self.scroll.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter)
        self.scroll.viewport().installEventFilter(self)

        layout = QVBoxLayout(self)
        layout.addLayout(bar)
        layout.addWidget(self.scroll)

    # ---- 对外接口 ----

    def open_path(self, path: str | Path, display_name: str | None = None) -> None:
        try:
            pdf = pdfium.PdfDocument(str(path))
            count = len(pdf)
            if count < 1:
                raise ValueError("PDF 页数为 0")
        except Exception as exc:
            self._pdf = None
            self.image_label.clear()
            self.image_label.setFixedSize(320, 400)
            self.image_label.setText(f"无法打开 PDF：{type(exc).__name__}: {exc}")
            return
        self._pdf = pdf
        self._path = Path(path)
        self.page_spin.blockSignals(True)
        self.page_spin.setRange(1, count)
        self.page_spin.setValue(1)
        self.page_spin.blockSignals(False)
        self.total_label.setText(f"/ {count}")
        self.info_label.setText(display_name or self._path.name)
        self._render()

    def clear(self) -> None:
        self._pdf = None
        self._path = None
        self._highlight = None
        self.image_label.clear()
        self.image_label.setFixedSize(320, 400)
        self.image_label.setText("未打开文档")
        self.total_label.setText("/ 0")
        self.info_label.setText("未打开文档")

    # ---- 检索联动高亮 ----

    @staticmethod
    def _bbox_is_trustworthy(bbox) -> bool:
        """归一化 bbox 可信判定：4 元素、0–1 内、左上/右下关系成立。"""
        if not isinstance(bbox, (tuple, list)) or len(bbox) != 4:
            return False
        try:
            x0, y0, x1, y1 = (float(v) for v in bbox)
        except (TypeError, ValueError):
            return False
        return all(0.0 <= v <= 1.0 for v in (x0, y0, x1, y1)) and x0 < x1 and y0 < y1

    def set_highlight(self, page_index: int, bbox) -> None:
        """定位到指定页并高亮归一化 bbox 区域。

        bbox 不可信时退化为仅定位页码（不绘制高亮，不伪造位置）。
        """
        if self._pdf is None:
            return
        if not self._bbox_is_trustworthy(bbox):
            self.clear_highlight()
            self.page_spin.setValue(max(self.page_spin.minimum(),
                                        min(self.page_spin.maximum(),
                                            int(page_index) + 1)))
            return
        index = max(0, int(page_index))
        self._highlight = (index, (float(bbox[0]), float(bbox[1]),
                                   float(bbox[2]), float(bbox[3])))
        if self.page_spin.value() == index + 1:
            self._render()
        else:
            self.page_spin.setValue(index + 1)

    def clear_highlight(self) -> None:
        if self._highlight is None:
            return
        self._highlight = None
        self._render()

    def page_count(self) -> int:
        return len(self._pdf) if self._pdf is not None else 0

    def current_page(self) -> int:
        return self.page_spin.value()

    def has_rendered_page(self) -> bool:
        return self.image_label.pixmap() is not None and not self.image_label.pixmap().isNull()

    # ---- 缩放 ----

    def set_zoom(self, factor: float) -> None:
        """切到手动百分比缩放（与原有行为一致）。"""
        self._zoom = max(0.25, min(4.0, float(factor)))
        self._fit_mode = None
        self.zoom_combo.blockSignals(True)
        text = f"{int(round(self._zoom * 100))}%"
        if self.zoom_combo.findText(text) < 0:
            self.zoom_combo.addItem(text)
        self.zoom_combo.setCurrentText(text)
        self.zoom_combo.blockSignals(False)
        self._render()

    def zoom_factor(self) -> float:
        """手动缩放系数（「适合整页」时为按当前视口换算出的等效系数）。"""
        if self._fit_mode is None:
            return self._zoom
        size = self._page_size_points()
        if size is None:
            return 1.0
        page_w, page_h = size
        return self.display_scale(page_w, page_h) / RENDER_BASE_SCALE

    def fit_mode(self) -> str | None:
        return self._fit_mode

    def set_fit_mode(self, mode: str | None) -> None:
        """切到「适合整页 / 适合宽度」；None 表示保持当前手动缩放。"""
        if mode not in (ZOOM_FIT_PAGE, ZOOM_FIT_WIDTH):
            return
        self._fit_mode = mode
        self.zoom_combo.blockSignals(True)
        self.zoom_combo.setCurrentText(mode)
        self.zoom_combo.blockSignals(False)
        self._render()

    def viewport_size(self) -> tuple[int, int]:
        size = self.scroll.viewport().size()
        return size.width(), size.height()

    def display_scale(self, page_w: float, page_h: float) -> float:
        """当前模式下的显示系数（逻辑像素 / PDF 点）。"""
        if self._fit_mode is None:
            return RENDER_BASE_SCALE * self._zoom
        vw, vh = self.viewport_size()
        avail_w = max(60, vw - 2 * FIT_PADDING)
        avail_h = max(60, vh - 2 * FIT_PADDING)
        if self._fit_mode == ZOOM_FIT_WIDTH:
            return avail_w / page_w
        return min(avail_w / page_w, avail_h / page_h)

    # ---- 内部实现 ----

    def _page_size_points(self) -> tuple[float, float] | None:
        """当前页显示尺寸（pt，旋转已生效）。"""
        if self._pdf is None:
            return None
        try:
            page = self._pdf[self.page_spin.value() - 1]
            width, height = page.get_size()
        except Exception:
            return None
        if width <= 0 or height <= 0:
            return None
        return float(width), float(height)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt 命名
        # 视口尺寸变化：适合模式下自动重算比例，保证整页始终完整可见
        if (watched is self.scroll.viewport()
                and event.type() == QEvent.Type.Resize
                and self._fit_mode is not None):
            self._render_if_viewport_changed()
        return super().eventFilter(watched, event)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().resizeEvent(event)
        if self._fit_mode is not None:
            self._render_if_viewport_changed()

    def _render_if_viewport_changed(self) -> None:
        size = self.viewport_size()
        if size == self._last_viewport:
            return
        self._render()

    def _step_page(self, delta: int) -> None:
        target = self.page_spin.value() + delta
        self.page_spin.setValue(max(self.page_spin.minimum(), min(self.page_spin.maximum(), target)))

    def _on_zoom_changed(self, text: str) -> None:
        if text in (ZOOM_FIT_PAGE, ZOOM_FIT_WIDTH):
            self._fit_mode = text
            self._render()
            return
        try:
            self._zoom = int(text.rstrip("%")) / 100.0
        except ValueError:
            return
        self._fit_mode = None
        self._render()

    def _render(self) -> None:
        if self._pdf is None or self._render_guard:
            return
        size = self._page_size_points()
        if size is None:
            return
        page_w, page_h = size
        index = self.page_spin.value() - 1
        display = self.display_scale(page_w, page_h)
        dpr = float(self.devicePixelRatioF() or 1.0)
        # 位图密度：不低于最低渲染密度，且受最大像素约束（避免超大页面吃内存）
        render_scale = max(display, MIN_RENDER_SCALE) * dpr
        render_scale = min(render_scale, MAX_PIXELS / max(page_w, page_h))
        target_w = max(1, int(round(page_w * display * dpr)))
        target_h = max(1, int(round(page_h * display * dpr)))
        self._render_guard = True
        try:
            page = self._pdf[index]
            bitmap = page.render(scale=render_scale)
            mode = getattr(bitmap, "mode", None)
            qformat = _MODE_TO_QFORMAT.get(mode)
            if qformat is None:
                raise RuntimeError(f"不支持的位图模式 {mode!r}")
            image = QImage(
                bitmap.buffer,
                bitmap.width,
                bitmap.height,
                bitmap.stride,
                qformat,
            )
            if image.isNull():
                raise RuntimeError("位图转换失败")
            pixmap = QPixmap.fromImage(image.copy())
            # 位图密度高于/低于目标显示尺寸时统一缩放到目标（保持整页比例）
            if (pixmap.width() != target_w or pixmap.height() != target_h):
                pixmap = pixmap.scaled(target_w, target_h,
                                       Qt.AspectRatioMode.KeepAspectRatio,
                                       Qt.TransformationMode.SmoothTransformation)
            # 检索命中高亮：归一化 bbox × 位图尺寸（任意缩放/任意模式均正确）
            if (self._highlight is not None and self._highlight[0] == index
                    and not pixmap.isNull()):
                painter = QPainter(pixmap)
                painter.fillRect(int(self._highlight[1][0] * pixmap.width()),
                                 int(self._highlight[1][1] * pixmap.height()),
                                 max(1, int((self._highlight[1][2] - self._highlight[1][0])
                                            * pixmap.width())),
                                 max(1, int((self._highlight[1][3] - self._highlight[1][1])
                                            * pixmap.height())),
                                 HIGHLIGHT_COLOR)
                painter.end()
            if dpr != 1.0:
                pixmap.setDevicePixelRatio(dpr)
            self.image_label.setPixmap(pixmap)
            # 显式设定页面控件尺寸（逻辑像素）：比视口大则滚动，否则居中
            self.image_label.setFixedSize(max(1, math.ceil(target_w / dpr)),
                                          max(1, math.ceil(target_h / dpr)))
            self._last_viewport = self.viewport_size()
        except Exception as exc:
            self.image_label.clear()
            self.image_label.setFixedSize(320, 400)
            self.image_label.setText(f"渲染第 {index + 1} 页失败：{type(exc).__name__}: {exc}")
        finally:
            self._render_guard = False
