"""任务包2 · T2-03：坐标语义核实与归一化单元测试（纯离线，零网络）。

覆盖：
- 0–1000 网格 / 页面单位两种候选空间的判别（有 layout 与无 layout）；
- 越界、零面积、坐标空间无法唯一确定时必须判为 unverified；
- DeepSeek det 网格的判别依据（大图渲染 + 覆盖度）；
- 旋转页 / 裁剪页的显示空间换算（否则坐标整体错位）。
"""

from __future__ import annotations

import pymupdf
import pytest

from ocr_agent.parsing import coords


# ---------------------------------------------------------------------------
# 基础换算


def test_normalize_rect_rejects_out_of_range_and_zero_area():
    assert coords.normalize_rect([10, 10, 100, 100], 200, 200) == pytest.approx(
        (0.05, 0.05, 0.5, 0.5))
    assert coords.normalize_rect([10, 10, 300, 100], 200, 200) is None, "越界必须拒绝"
    assert coords.normalize_rect([100, 10, 100, 100], 200, 200) is None, "零宽必须拒绝"
    assert coords.normalize_rect([100, 100, 10, 10], 200, 200) is None, "左上右下颠倒必须拒绝"
    assert coords.normalize_rect([0, 0, 10, 10], 0, 200) is None, "页面尺寸非法必须拒绝"


def test_aspect_matches_tolerance():
    assert coords.aspect_matches(930, 1314, 595.28, 841.89)
    assert not coords.aspect_matches(1314, 930, 595.28, 841.89), "横竖颠倒的页面必须识别为不一致"


def test_convert_page_bbox_by_space():
    assert coords.convert_page_bbox([100, 200, 900, 800], coords.SPACE_1000,
                                    (930, 1314)) == pytest.approx((0.1, 0.2, 0.9, 0.8))
    assert coords.convert_page_bbox([93, 131.4, 837, 1051.2], coords.SPACE_PAGE,
                                    (930, 1314)) == pytest.approx((0.1, 0.1, 0.9, 0.8))


# ---------------------------------------------------------------------------
# 空间判别


def test_bbox_space_verified_as_1000_grid_by_out_of_range():
    """取值超过页面尺寸 → 页面单位假设不成立，只能是 0–1000 网格。"""
    page_sizes = {0: (930.0, 1314.0)}
    items = [(0, [100, 200, 980, 1000]), (0, [120, 150, 940, 300])]
    check = coords.check_bbox_space(items, page_sizes)
    assert check.verified and check.space == coords.SPACE_1000
    assert check.in_bounds == 2
    assert "页面单位假设不成立" in check.reason or "唯一合法" in check.reason


def test_bbox_space_verified_by_layout_match():
    """两个候选都在范围内时，用 layout 还原比对选出唯一答案。"""
    page_sizes = {0: (2000.0, 3000.0)}
    items = [(0, [100, 200, 900, 800])]
    grid_boxes = {0: [[200.0, 600.0, 1800.0, 2400.0]]}  # 与 /1000*页面尺寸 一致
    check = coords.check_bbox_space(items, page_sizes, grid_boxes)
    assert check.verified and check.space == coords.SPACE_1000
    assert check.layout_matched == 1

    page_boxes = {0: [[100.0, 200.0, 900.0, 800.0]]}    # 与页面单位直接一致
    check2 = coords.check_bbox_space(items, page_sizes, page_boxes)
    assert check2.verified and check2.space == coords.SPACE_PAGE


def test_bbox_space_ambiguous_without_layout_is_unverified():
    """两种解释都合法、又没有 layout 可对照 → 必须拒绝（保持 page_only）。"""
    page_sizes = {0: (2000.0, 3000.0)}
    items = [(0, [100, 200, 900, 800])]
    check = coords.check_bbox_space(items, page_sizes)
    assert not check.verified
    assert check.space is None
    assert "无法唯一确定" in check.reason


def test_bbox_space_layout_mismatch_is_unverified():
    page_sizes = {0: (2000.0, 3000.0)}
    items = [(0, [100, 200, 900, 800])]
    unrelated = {0: [[10.0, 10.0, 20.0, 20.0]]}
    check = coords.check_bbox_space(items, page_sizes, unrelated)
    assert not check.verified
    assert "吻合率" in check.reason


def test_bbox_space_empty_items_unverified():
    check = coords.check_bbox_space([], {0: (600.0, 800.0)})
    assert not check.verified


def test_check_bbox_space_records_candidates():
    check = coords.check_bbox_space([(0, [100, 200, 980, 1000])], {0: (930.0, 1314.0)})
    payload = check.as_dict()
    assert payload["status"] == "verified"
    assert payload["space"] == coords.SPACE_1000
    assert set(payload["candidates"]) == {coords.SPACE_1000, coords.SPACE_PAGE}
    assert payload["candidates"][coords.SPACE_PAGE]["valid"] == 0


# ---------------------------------------------------------------------------
# DeepSeek det 网格


def test_det_grid_verified_when_pixel_hypothesis_implausible():
    dets = [[100, 100, 900, 950], [50, 60, 980, 990]]
    check = coords.check_det_grid(dets, image_size=(1654, 2339), page_size=(595, 842))
    assert check.verified and check.space == coords.SPACE_1000
    assert "假设不成立" in check.reason


def test_det_grid_rejected_when_values_exceed_grid():
    check = coords.check_det_grid([[10, 10, 1200, 300]], image_size=(1654, 2339))
    assert not check.verified
    assert "0–1000" in check.reason


def test_det_grid_unverified_without_discriminating_evidence():
    """图像与页面尺寸都未知时无法排除其他解释，必须拒绝。"""
    check = coords.check_det_grid([[10, 10, 900, 900]])
    assert not check.verified


def test_det_grid_rejects_invalid_rects():
    check = coords.check_det_grid([[100, 100, 50, 200]], image_size=(1654, 2339))
    assert not check.verified


def test_det_to_normalized():
    assert coords.det_to_normalized([100, 200, 900, 800]) == pytest.approx(
        (0.1, 0.2, 0.9, 0.8))
    assert coords.det_to_normalized([100, 100, 100, 200]) is None


# ---------------------------------------------------------------------------
# 页面几何：旋转与裁剪


def _rotated_pdf(tmp_path):
    path = tmp_path / "rotated.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((100, 100), "ROTATED", fontsize=20)
    page.set_rotation(90)
    doc.save(str(path))
    doc.close()
    return path


def test_pdf_rect_to_display_applies_rotation(tmp_path):
    path = _rotated_pdf(tmp_path)
    with pymupdf.open(str(path)) as doc:
        page = doc[0]
        assert page.rect.width == 842 and page.rect.height == 595
        display = coords.pdf_rect_to_display(page, (100, 78.5, 165.58, 105.98))
        # 旋转 90°：x' = 页高 - y，y' = x
        assert abs(display[0] - (842 - 105.98)) < 0.01
        assert abs(display[1] - 100) < 0.01
        normalized = coords.normalize_rect(display, page.rect.width, page.rect.height)
        assert normalized is not None
        assert normalized[0] > 0.8, "旋转后文字应落在显示页右侧"
        assert 0.15 < normalized[3] < 0.35, "旋转后文字应落在显示页上部"


def test_read_page_geometry_reports_rotation_and_crop(tmp_path):
    path = tmp_path / "crop_rot.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.set_cropbox(pymupdf.Rect(50, 50, 545, 792))
    page.set_rotation(270)
    doc.save(str(path))
    doc.close()

    geometry = coords.read_page_geometry(path)
    info = geometry[0]
    assert info.rotation == 270
    assert (info.width_pt, info.height_pt) == (742.0, 495.0), "显示尺寸应已应用旋转"
    assert info.cropbox == (50.0, 50.0, 545.0, 792.0)
    assert info.rotated is True
    assert info.as_dict()["rotation"] == 270
