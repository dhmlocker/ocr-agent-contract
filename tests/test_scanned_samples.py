"""阶段 2 · T2 测试准备核查：至少 3 份清晰扫描样本 + 真值先于 OCR 固定。"""

import json
from pathlib import Path

import pymupdf
import pytest

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"

# 至少 3 份扫描样本（版式 A/B/C：字体、字号、DPI、页数、内容均不同）
SCANNED_SAMPLES = [
    ("synthetic_contract_scanned.pdf", "synthetic_contract_ground_truth.json"),
    ("synthetic_contract_002_scanned.pdf", "synthetic_contract_002_ground_truth.json"),
    ("synthetic_contract_003_scanned.pdf", "synthetic_contract_003_ground_truth.json"),
]


def test_at_least_three_scanned_samples_with_truth():
    for scanned_name, truth_name in SCANNED_SAMPLES:
        scanned = FIXTURES / scanned_name
        truth = FIXTURES / truth_name
        assert scanned.is_file(), f"缺少扫描样本: {scanned_name}"
        assert truth.is_file(), f"缺少真值: {truth_name}"


@pytest.mark.parametrize("scanned_name,truth_name", SCANNED_SAMPLES)
def test_truth_fixed_and_consistent_with_scan(scanned_name: str, truth_name: str):
    truth = json.loads((FIXTURES / truth_name).read_text(encoding="utf-8"))
    assert truth["synthetic"] is True
    assert truth["scan_render_dpi"] >= 150, "清晰扫描样本渲染 DPI 应 >= 150"
    assert truth["pages"] and all(p["full_text"].strip() for p in truth["pages"]), \
        "每页真值全文必须先于 OCR 固定且非空"
    assert truth["expected_fields"], "应包含期望字段（供后续阶段使用）"

    with pymupdf.open(str(FIXTURES / scanned_name)) as doc:
        assert doc.page_count == truth["page_count"]
        for page in doc:
            # 扫描样本必须仍为纯图像（无文字层），OCR 结果才可信
            assert page.get_text("text").strip() == ""
            assert page.get_images(full=False)
