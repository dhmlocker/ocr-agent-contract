"""任务包2 定向修复：PDF 预览「适合整页 / 适合宽度 / 手动缩放」离屏测试。

覆盖用户验收问题一：缩放到 50% 仍看不到完整一页。
断言的是"逻辑尺寸"（pixmap 尺寸 / devicePixelRatio），与屏幕 DPI 无关。
"""

from __future__ import annotations

import os

import pymupdf
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from conftest import NATIVE_PDF  # noqa: E402
from ocr_agent.gui.pdf_preview import (  # noqa: E402
    FIT_PADDING,
    ZOOM_FIT_PAGE,
    ZOOM_FIT_WIDTH,
    PdfPreview,
)


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def _open(qapp, size=(900, 700)) -> PdfPreview:  # noqa: ARG001
    preview = PdfPreview()
    preview.resize(*size)
    preview.show()
    QTest.qWait(60)
    preview.open_path(NATIVE_PDF)
    QTest.qWait(60)
    return preview


def _logical(pixmap) -> tuple[float, float]:
    dpr = pixmap.devicePixelRatio() or 1.0
    return pixmap.width() / dpr, pixmap.height() / dpr


def _page_size() -> tuple[float, float]:
    with pymupdf.open(str(NATIVE_PDF)) as pdf:
        rect = pdf[0].rect
        return float(rect.width), float(rect.height)


def test_whole_page_visible_by_default(qapp):  # noqa: ARG001
    """默认「适合整页」：整页完整可见（不裁切、不出现水平偏移）。"""
    preview = _open(qapp)
    try:
        assert preview.fit_mode() == ZOOM_FIT_PAGE
        pixmap = preview.image_label.pixmap()
        assert pixmap is not None and not pixmap.isNull()
        width, height = _logical(pixmap)
        view_w, view_h = preview.viewport_size()
        assert width <= view_w and height <= view_h, \
            f"整页必须完整可见：图 {width:.0f}x{height:.0f} 视口 {view_w}x{view_h}"
        page_w, page_h = _page_size()
        assert abs(width / height - page_w / page_h) < 0.02, "不得拉伸变形"
        # 只有一条边贴边：高度通常先受限
        assert height >= view_h - 4 * FIT_PADDING
        assert preview.scroll.horizontalScrollBar().maximum() == 0, "整页模式不应有水平滚动"
        # 页面控件尺寸=页面逻辑尺寸（不裁切）；比视口小时由滚动区域居中，
        # 因此不会出现水平偏移（水平滚动条范围必须为 0）
        assert abs(preview.image_label.width() - width) <= 2, "页面控件不得裁切位图"
        assert preview.image_label.x() >= 0, "页面不能被推到视口左侧之外"
    finally:
        preview.close()


def test_fit_page_follows_viewport_resize(qapp):  # noqa: ARG001
    """窗口/分割条变小后仍需整页可见（自动重算比例）。"""
    preview = _open(qapp, (900, 700))
    try:
        before = _logical(preview.image_label.pixmap())
        preview.resize(700, 520)
        QTest.qWait(80)
        after = _logical(preview.image_label.pixmap())
        assert after[0] < before[0] and after[1] < before[1], "缩放比例应随视口变小"
        view_w, view_h = preview.viewport_size()
        assert after[0] <= view_w and after[1] <= view_h
        assert preview.scroll.horizontalScrollBar().maximum() == 0
    finally:
        preview.close()


def test_fit_width_fills_viewport_width(qapp):  # noqa: ARG001
    preview = _open(qapp)
    try:
        preview.set_fit_mode(ZOOM_FIT_WIDTH)
        QTest.qWait(60)
        width, _ = _logical(preview.image_label.pixmap())
        view_w, _ = preview.viewport_size()
        assert abs(width - (view_w - 2 * FIT_PADDING)) <= 3, "适合宽度应铺满视口宽度"
    finally:
        preview.close()


def test_manual_zoom_keeps_size_and_scrolls(qapp):  # noqa: ARG001
    """手动缩放以统一 100% 基准（96 DPI：1 pt → 4/3 逻辑像素）缩放，
    50% 与 100% 对同一页面具有严格 0.5 比例（任务包5 整改）。"""
    preview = _open(qapp)
    try:
        page_w, page_h = _page_size()
        base = 96.0 / 72.0
        preview.set_zoom(1.0)
        QTest.qWait(60)
        width, height = _logical(preview.image_label.pixmap())
        assert abs(width - page_w * base) <= 2, "100% = 96 DPI（1 pt → 4/3 逻辑像素）"
        assert abs(height - page_h * base) <= 2
        assert preview.fit_mode() is None
        assert preview.zoom_factor() == pytest.approx(1.0)
        assert preview.scroll.verticalScrollBar().maximum() > 0, "100% 时页面高于视口，应可滚动"

        preview.set_zoom(0.5)
        QTest.qWait(60)
        width50, height50 = _logical(preview.image_label.pixmap())
        assert abs(width50 - page_w * base * 0.5) <= 2, "50% 与 100% 严格 0.5 比例"
        assert abs(height50 - page_h * base * 0.5) <= 2
        assert width / width50 == pytest.approx(2.0, abs=0.02)
    finally:
        preview.close()


def test_back_to_fit_page_after_manual_zoom(qapp):  # noqa: ARG001
    preview = _open(qapp)
    try:
        preview.set_zoom(2.0)
        QTest.qWait(40)
        preview.set_fit_mode(ZOOM_FIT_PAGE)
        QTest.qWait(60)
        assert preview.zoom_combo.currentText() == ZOOM_FIT_PAGE
        width, height = _logical(preview.image_label.pixmap())
        view_w, view_h = preview.viewport_size()
        assert width <= view_w and height <= view_h
    finally:
        preview.close()


def test_highlight_and_page_change_in_fit_mode(qapp):  # noqa: ARG001
    """高亮与翻页在「适合整页」下仍工作（不破坏检索跳转/证据定位）。"""
    preview = _open(qapp)
    try:
        preview.set_highlight(1, (0.1, 0.1, 0.5, 0.2))
        QTest.qWait(60)
        assert preview.current_page() == 2
        pixmap = preview.image_label.pixmap()
        assert pixmap is not None and not pixmap.isNull()
        width, height = _logical(pixmap)
        view_w, view_h = preview.viewport_size()
        assert width <= view_w and height <= view_h
        # 高亮区域中心像素应被着色（非纯白页面）
        image = pixmap.toImage()
        center = image.pixelColor(int(image.width() * 0.3), int(image.height() * 0.15))
        assert center.red() > 200 and center.green() > 150 and center.blue() < 200, \
            "高亮区域应可辨识"

        preview.clear_highlight()
        preview.page_spin.setValue(1)
        QTest.qWait(60)
        assert preview.current_page() == 1
        assert preview.fit_mode() == ZOOM_FIT_PAGE
    finally:
        preview.close()
