"""生成任务包3 的高保真合成合同样本（不同合同类型/措辞）。

产出（写入 tests/fixtures/，全部虚构内容，可重复生成）：
- ``t3_construction_contract.pdf``：建设工程施工合同（发包人/承包人/合同价款/工期/付款阶段）；
- ``t3_purchase_contract.pdf``：设备采购合同（买方/卖方/总货款/交货期限）。

用途：验证"不同合同类型措辞"下的候选召回与语义抽取泛化，不针对任何真实合同。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pymupdf

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "tests" / "fixtures"
FONT = "china-s"
A4 = (595, 842)
META_DATE = "D:20260101090000"

CONSTRUCTION_PAGES = [
    ["建设工程施工合同",
     "合同编号：BH-2026-001",
     "项目名称：滨海新区综合管廊工程"],
    ["第一部分 合同协议书",
     "发包人（甲方）：滨海新区建设投资有限公司",
     "承包人（乙方）：恒泰建筑工程有限公司",
     "合同价款：人民币贰佰万元整（￥2,000,000.00）。"],
    ["二、合同工期",
     "开工日期：2026年3月1日",
     "竣工日期：2026年8月27日",
     "工期总日历天数：180天",
     "三、付款安排",
     "预付款为合同价款的 20%，开工前支付。",
     "竣工验收合格后支付至合同价款的 97%，余款 3% 作为质量保证金，保修期满后支付。"],
]

PURCHASE_PAGES = [
    ["设备采购合同",
     "合同编号：CG-2026-017"],
    ["第一条 合同双方",
     "买方：滨海市人民医院",
     "卖方：恒信医疗设备有限公司",
     "第二条 合同价款",
     "合同总货款为人民币叁拾万元整（￥300,000.00）。",
     "第三条 交货与付款",
     "交货时间：合同签订后 30 日内交付。",
     "付款：验收合格后 15 个工作日内支付全部货款。"],
]


def _build(path: Path, pages: list[list[str]]) -> None:
    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page(width=A4[0], height=A4[1])
        for offset, line in enumerate(lines):
            page.insert_text(pymupdf.Point(60, 90 + offset * 28), line,
                             fontname=FONT, fontsize=13)
    doc.set_metadata({"creationDate": META_DATE, "modDate": META_DATE})
    doc.save(str(path), garbage=3, deflate=True)
    doc.close()


def main() -> int:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    for name, pages in (("t3_construction_contract.pdf", CONSTRUCTION_PAGES),
                        ("t3_purchase_contract.pdf", PURCHASE_PAGES)):
        path = FIXTURES / name
        _build(path, pages)
        print(f"{name}: {path.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
