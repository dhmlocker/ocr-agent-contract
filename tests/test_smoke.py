"""阶段 0 基础冒烟测试。

验证：包可导入；合成原生/扫描 PDF 与真值存在、可打开、内容符合真值；
扫描版无可直接提取的文字层；样本可由脚本重新生成（真值一致）。
这些测试只针对 tests/fixtures/ 下的合成样本，不依赖任何真实合同。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pymupdf

import ocr_agent

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "tests" / "fixtures"
NATIVE = FIXTURES / "synthetic_contract_native.pdf"
SCANNED = FIXTURES / "synthetic_contract_scanned.pdf"
TRUTH = FIXTURES / "synthetic_contract_ground_truth.json"


def _squash(text: str) -> str:
    """去掉全部空白（换行/空格），用于跨行文本匹配。"""
    return "".join(text.split())


def test_package_importable() -> None:
    assert ocr_agent.__version__


def test_fixtures_present() -> None:
    for path in (NATIVE, SCANNED, TRUTH):
        assert path.is_file(), f"缺少合成样本: {path.name}"


def test_truth_readable() -> None:
    data = json.loads(TRUTH.read_text(encoding="utf-8"))
    assert data["sample_id"] == "SYN-C-001"
    assert data["synthetic"] is True
    assert data["page_count"] == 2
    assert [p["index"] for p in data["pages"]] == [0, 1]
    fields = data["expected_fields"]
    for key in ("party_a", "party_b", "total_amount_text", "sign_date",
                "prepayment", "final_payment"):
        assert key in fields, f"真值缺少期望字段: {key}"


def test_native_pdf_text_layer() -> None:
    truth = json.loads(TRUTH.read_text(encoding="utf-8"))
    with pymupdf.open(str(NATIVE)) as doc:
        assert doc.page_count == truth["page_count"]
        full_text = "\n".join(page.get_text("text") for page in doc)
    squashed = _squash(full_text)
    # 关键短语可读回（含跨行连接）
    for phrase in ("验收合格后十个工作日内", "星河科技有限公司",
                   "明澈软件开发有限公司", "人民币壹拾万元整"):
        assert phrase in squashed, f"原生 PDF 缺少关键文本: {phrase}"
    # 真值逐行命中（空白归一后）
    for page_truth in truth["pages"]:
        for line in page_truth["full_text"].splitlines():
            assert _squash(line) in squashed, f"缺失真值行: {line}"


def test_scanned_pdf_has_no_text_layer() -> None:
    with pymupdf.open(str(SCANNED)) as doc:
        assert doc.page_count == 2
        for page in doc:
            # 扫描版不得具有可直接提取的文字层（阶段 2 的 OCR 输入前提）
            assert page.get_text("text").strip() == "", \
                f"第 {page.number} 页存在文字层，扫描样本不合格"
            assert page.get_images(full=False), \
                f"第 {page.number} 页缺少整页位图"
            # 位图应含墨迹（非空白页）
            pix = page.get_pixmap(dpi=72)
            assert min(pix.samples) < 200, f"第 {page.number} 页位图近乎空白"


def test_scanned_same_geometry_as_native() -> None:
    with pymupdf.open(str(NATIVE)) as native, pymupdf.open(str(SCANNED)) as scanned:
        assert native.page_count == scanned.page_count
        for pn, ps in zip(native, scanned):
            assert abs(pn.rect.width - ps.rect.width) < 1.0
            assert abs(pn.rect.height - ps.rect.height) < 1.0


def test_samples_regenerable(tmp_path: Path) -> None:
    """合成样本可由脚本重新生成，且真值内容与已提交版本一致。"""
    script = REPO_ROOT / "scripts" / "make_synthetic_samples.py"
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    result = subprocess.run(
        [sys.executable, "-I", str(script), "--out", str(tmp_path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        env=env, timeout=180,
    )
    assert result.returncode == 0, f"重新生成失败:\n{result.stdout}\n{result.stderr}"
    for name in ("synthetic_contract_native.pdf", "synthetic_contract_scanned.pdf",
                 "synthetic_contract_ground_truth.json"):
        assert (tmp_path / name).is_file(), f"重新生成缺少 {name}"
    regenerated = json.loads(
        (tmp_path / "synthetic_contract_ground_truth.json").read_text(encoding="utf-8"))
    committed = json.loads(TRUTH.read_text(encoding="utf-8"))
    assert regenerated["pages"] == committed["pages"]
    assert regenerated["expected_fields"] == committed["expected_fields"]
