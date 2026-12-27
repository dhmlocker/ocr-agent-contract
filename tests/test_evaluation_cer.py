"""CER 计算规则单元测试（规则先于 OCR 运行固定）。"""

import pytest

from ocr_agent.evaluation.cer import (
    aggregate_cer,
    compute_cer,
    levenshtein_distance,
    normalize_ocr_text,
)


def test_normalize_folds_fullwidth_and_whitespace():
    # 全角标点/数字折叠为半角；空白全部移除；小写化
    assert normalize_ocr_text("（Ｙｅｓ）  １００，０００") == "(yes)100,000"
    assert normalize_ocr_text("￥100,000.00") == "¥100,000.00"
    assert normalize_ocr_text("第一 条\n第二\t条") == "第一条第二条"


def test_levenshtein_basic():
    assert levenshtein_distance("", "") == 0
    assert levenshtein_distance("abc", "abc") == 0
    assert levenshtein_distance("abc", "axc") == 1   # 替换
    assert levenshtein_distance("abc", "abxc") == 1  # 插入
    assert levenshtein_distance("abc", "ac") == 1    # 删除
    assert levenshtein_distance("kitten", "sitting") == 3


def test_cer_identical_is_zero():
    result = compute_cer("甲方应于验收合格后十个工作日内支付尾款。",
                         "甲方应于验收合格后十个工作日内支付尾款。")
    assert result.cer == 0.0


def test_cer_counts_substitution():
    result = compute_cer("甲方乙方", "甲方丙方")
    assert result.cer == pytest.approx(1 / 4)
    assert result.distance == 1


def test_cer_insensitive_to_case_width_whitespace():
    result = compute_cer("（￥100,000.00）", " (¥100,000.00 ) ")
    assert result.cer == 0.0


def test_cer_insertion_penalty():
    result = compute_cer("AB", "AAB")
    assert result.cer == pytest.approx(0.5)


def test_cer_empty_reference_convention():
    assert compute_cer("", "").cer == 0.0
    assert compute_cer("", "有输出").cer == 1.0


def test_aggregate_cer_totals_distance_over_total_ref():
    # 页1：距离1/长度4；页2：距离2/长度6 → 总体 3/10
    items = [("甲乙丙丁", "甲乙丙戊"), ("一二三四五六", "一二XX五六")]
    result = aggregate_cer(items)
    assert result.ref_chars == 10
    assert result.distance == 3
    assert result.cer == pytest.approx(0.3)


def test_aggregate_cer_skips_empty_reference():
    result = aggregate_cer([("", "ignored"), ("甲乙", "甲乙")])
    assert result.cer == 0.0
    assert result.ref_chars == 2
