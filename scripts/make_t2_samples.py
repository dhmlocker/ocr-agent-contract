"""生成任务包2 所需的版式合成样本（原生 / 扫描 / 混合 / 旋转 / 表格）。

产出（写入 tests/fixtures/，可重复生成，全部为虚构测试内容）：
- ``t2_mixed_native_scan.pdf``：3 页 = 原生文字页 + 纯图像扫描页 + 原生文字页；
- ``t2_rotated_native.pdf``：2 页 = 正常页 + ``/Rotate 90`` 旋转页（含文字层）；
- ``t2_table_scan.pdf``：1 页 = 带框线表格的图像扫描页（无文字层）；
- ``t2_crosspage_analysis.pdf``：3 页 = 第 1 页无合同要素、第 2/3 页含字段（验证整份文档参与分析）。

说明：
- 只用 PyMuPDF 内置 CJK 字体（china-s），无需外部字体文件；
- 图像按固定 DPI 渲染，样本体积小、可提交到 Git；
- 这些样本只用于解析/坐标/表格的自动化验证，不代表真实合同版式能力。

用法：``uv run python scripts/make_t2_samples.py``
"""

from __future__ import annotations

import sys
from pathlib import Path

import pymupdf

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "tests" / "fixtures"
FONT = "china-s"
A4 = (595, 842)
SCAN_DPI = 130
META_DATE = "D:20260101090000"

MIXED_PAGES = [
    ["合成混合版式样本（第 1 页 · 原生文字层）",
     "第一条 本页文字由 PDF 文字层直接提供，不经过 OCR。",
     "付款安排：合同签订后十个工作日内支付合同总价款的 30%。"],
    ["合成混合版式样本（第 2 页 · 扫描图像页）",
     "第二条 本页只有页面图像，没有文字层，需要 OCR 才能获得文字。",
     "履约计划：分三个阶段交付，每阶段验收合格后支付相应款项。"],
    ["合成混合版式样本（第 3 页 · 原生文字层）",
     "第三条 本页同样为原生文字层，用于验证混合 PDF 的逐页解析。",
     "签署日期：2026年1月10日。"],
]

ROTATED_PAGES = [
    ["合成旋转版式样本（第 1 页 · 正常方向）",
     "第一条 本页方向正常，用于对照。",
     "坐标核实：文字块应当落在页面左上区域。"],
    ["合成旋转版式样本（第 2 页 · 页面旋转 90 度）",
     "第二条 本页 /Rotate=90，阅读器显示方向与文字层坐标不同。",
     "坐标核实：必须做旋转矩阵换算，否则整页坐标错位。"],
]

CROSSPAGE_PAGES = [
    ["合成跨页分析样本（第 1 页 · 封面）",
     "本文件为软件测试用虚构文档，仅用于验证分析范围是否覆盖全部页面。",
     "第 1 页不含任何合同要素信息，字段全部出现在后续页面。"],
    ["第一条 合同双方",
     "甲方（委托方）：星河测试科技有限公司",
     "乙方（受托方）：明澈测试服务有限公司",
     "第二条 合同金额",
     "本合同总价款为人民币贰拾万元整（￥200,000.00）。"],
    ["第三条 履行安排",
     "履行期限：2026年3月1日至2026年8月31日",
     "付款安排：合同签订后支付合同总价款的 30%，验收合格后支付剩余款项。",
     "签署日期：2026年2月10日"],
]

TABLE_ROWS = [
    ["付款阶段", "付款比例", "金额（元）", "触发条件"],
    ["预付款", "30%", "30000.00", "合同签订后"],
    ["阶段款", "40%", "40000.00", "阶段验收合格后"],
    ["尾款", "30%", "30000.00", "整体验收合格后"],
]


def _new_page(doc: "pymupdf.Document") -> "pymupdf.Page":
    return doc.new_page(width=A4[0], height=A4[1])


def _insert_lines(page: "pymupdf.Page", lines: list[str], *, x: float = 60,
                  y: float = 90, size: float = 13, leading: float = 26) -> None:
    for offset, line in enumerate(lines):
        page.insert_text(pymupdf.Point(x, y + offset * leading), line,
                         fontname=FONT, fontsize=size)


def _render_page_image(page: "pymupdf.Page", dpi: int = SCAN_DPI) -> bytes:
    return page.get_pixmap(dpi=dpi).tobytes("png")


def build_mixed(path: Path) -> None:
    doc = pymupdf.open()
    _insert_lines(_new_page(doc), MIXED_PAGES[0])
    # 第 2 页：先把文字画在临时文档上，再整页作为图像插入（无文字层）
    temp = pymupdf.open()
    temp_page = _new_page(temp)
    _insert_lines(temp_page, MIXED_PAGES[1])
    image = _render_page_image(temp_page)
    temp.close()
    scan_page = _new_page(doc)
    scan_page.insert_image(pymupdf.Rect(0, 0, A4[0], A4[1]), stream=image)
    _insert_lines(_new_page(doc), MIXED_PAGES[2])
    doc.set_metadata({"creationDate": META_DATE, "modDate": META_DATE})
    doc.save(str(path), garbage=3, deflate=True)
    doc.close()


def build_rotated(path: Path) -> None:
    doc = pymupdf.open()
    _insert_lines(_new_page(doc), ROTATED_PAGES[0])
    rotated = _new_page(doc)
    _insert_lines(rotated, ROTATED_PAGES[1])
    rotated.set_rotation(90)
    doc.set_metadata({"creationDate": META_DATE, "modDate": META_DATE})
    doc.save(str(path), garbage=3, deflate=True)
    doc.close()


def build_table_scan(path: Path) -> None:
    temp = pymupdf.open()
    page = _new_page(temp)
    _insert_lines(page, ["合成表格样本（图像扫描页，无文字层）"], y=80, size=14)
    top = 120
    row_height = 42
    col_widths = [110, 90, 130, 165]
    left = 60
    for row, values in enumerate(TABLE_ROWS):
        x = left
        for col, value in enumerate(values):
            rect = pymupdf.Rect(x, top + row * row_height,
                                x + col_widths[col], top + (row + 1) * row_height)
            page.draw_rect(rect, color=(0, 0, 0), width=0.8)
            page.insert_text(pymupdf.Point(rect.x0 + 6, rect.y0 + 20), value,
                             fontname=FONT, fontsize=9)
            x += col_widths[col]
    image = _render_page_image(page)
    temp.close()
    doc = pymupdf.open()
    target = _new_page(doc)
    target.insert_image(pymupdf.Rect(0, 0, A4[0], A4[1]), stream=image)
    doc.set_metadata({"creationDate": META_DATE, "modDate": META_DATE})
    doc.save(str(path), garbage=3, deflate=True)
    doc.close()


def build_crosspage(path: Path) -> None:
    """3 页原生样本：第 1 页无合同要素，字段全部在第 2、3 页（验证分析覆盖面）。"""
    doc = pymupdf.open()
    for lines in CROSSPAGE_PAGES:
        _insert_lines(_new_page(doc), lines)
    doc.set_metadata({"creationDate": META_DATE, "modDate": META_DATE})
    doc.save(str(path), garbage=3, deflate=True)
    doc.close()


def main() -> int:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    targets = [
        ("t2_mixed_native_scan.pdf", build_mixed),
        ("t2_rotated_native.pdf", build_rotated),
        ("t2_table_scan.pdf", build_table_scan),
        ("t2_crosspage_analysis.pdf", build_crosspage),
    ]
    for name, builder in targets:
        path = FIXTURES / name
        builder(path)
        print(f"{name}: {path.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
