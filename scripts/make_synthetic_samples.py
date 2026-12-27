"""生成合成合同测试样本（阶段 0/2）。

产出（默认写入 tests/fixtures/）：
- SYN-C-001：原生+扫描（版式 A，黑体 10.5pt，150 DPI）——阶段 0 原有样本，输出保持不变
- SYN-C-002：原生+扫描（版式 B，楷体 12pt，160 DPI）——阶段 2 新增
- SYN-C-003：原生+扫描（版式 C，仿宋 10pt，170 DPI，单页）——阶段 2 新增

每个样本附带真值 JSON（逐页全文与期望字段）。**真值先于 OCR 固定**，
CER 验收以这些 JSON 为准。样本均为虚构合同，仅用于测试，非真实合同。

逐行排版、行宽受控，保证真值文本与插入文本逐行一致；渲染扫描件使用固定 DPI。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

SAMPLE_ID_001 = "SYN-C-001"
SAMPLE_ID_002 = "SYN-C-002"
SAMPLE_ID_003 = "SYN-C-003"

A4 = (595, 842)  # pt
FONT_DIR = Path("C:/Windows/Fonts")
FIXED_META_DATE = "D:20260101090000"


@dataclass
class SampleSpec:
    sample_id: str
    prefix: str                       # 文件名前缀（synthetic_contract[_00N]）
    font_candidates: list[Path]
    style_sizes: dict[str, float]     # title/heading/body/note/blank
    style_gaps: dict[str, float]
    margin_x: float
    top_y: float
    scan_dpi: int
    pages: list[list[tuple[str, str]]]
    language: str
    expected_fields: dict
    qa_samples: list[dict]
    notes: str


def _blocks001() -> list[list[tuple[str, str]]]:
    return [
        [
            ("title", "合成测试合同（SYN-C-001）"),
            ("blank", ""),
            ("note", "样本性质：本文件为脚本合成的虚构合同，仅供软件测试使用。"),
            ("note", "This synthetic contract is generated for software testing only."),
            ("blank", ""),
            ("heading", "第一条 合同双方"),
            ("body", "甲方（委托方）：星河科技有限公司"),
            ("body", "乙方（受托方）：明澈软件开发有限公司"),
            ("blank", ""),
            ("heading", "第二条 合同金额"),
            ("body", "本合同总价款为人民币壹拾万元整（￥100,000.00）。"),
            ("blank", ""),
            ("heading", "第三条 签署信息"),
            ("body", "签署日期：2026年1月30日"),
            ("body", "履行期限：2026年2月1日至2026年6月30日"),
            ("blank", ""),
            ("heading", "第四条 数据与保密"),
            ("body", "双方对履行本合同过程中知悉的对方数据负有保密义务。"),
        ],
        [
            ("heading", "第五条 验收"),
            ("body", "乙方完成开发后提交验收，甲方应在五个工作日内完成验收并出具结论。"),
            ("body", "验收合格以甲方书面确认为准。"),
            ("blank", ""),
            ("heading", "第六条 付款安排"),
            ("body", "6.1 预付款：本合同签订后五个工作日内，甲方向乙方支付合同总价款的30%。"),
            ("body", "6.2 尾款：验收合格后十个工作日内，甲方向乙方支付剩余70%的尾款。"),
            ("body", "6.3 乙方应在收到每笔款项后三个工作日内开具增值税专用发票。"),
            ("blank", ""),
            ("heading", "第七条 其他"),
            ("body", "本合同一式两份，双方各执一份，自签署之日起生效。"),
            ("body", "This agreement is a synthetic sample with mixed Chinese and English text."),
            ("blank", ""),
            ("body", "甲方（盖章）：星河科技有限公司"),
            ("body", "乙方（盖章）：明澈软件开发有限公司"),
        ],
    ]


def _blocks002() -> list[list[tuple[str, str]]]:
    return [
        [
            ("title", "设备维护服务合同（SYN-C-002）"),
            ("blank", ""),
            ("note", "本文件为脚本合成的虚构合同（版式 B），仅供 OCR 准确率测试。"),
            ("note", "Layout B: KaiTi glyphs, generated for OCR accuracy testing."),
            ("blank", ""),
            ("heading", "第一条 合同双方"),
            ("body", "甲方（委托方）：华云精密制造有限公司"),
            ("body", "乙方（受托方）：澄川技术服务有限公司"),
            ("blank", ""),
            ("heading", "第二条 服务费用"),
            ("body", "本合同服务费用总额为人民币伍万元整（￥50,000.00）。"),
            ("body", "上述费用包含全部人工、差旅与耗材成本。"),
            ("blank", ""),
            ("heading", "第三条 履行期限"),
            ("body", "服务期限自2026年3月15日起至2027年3月14日止。"),
        ],
        [
            ("heading", "第四条 付款方式"),
            ("body", "4.1 服务费按季度结算，每季度首月十日内支付上季度的25%。"),
            ("body", "4.2 逾期付款的，每逾期一日按未付金额的万分之五支付违约金。"),
            ("blank", ""),
            ("heading", "第五条 违约责任"),
            ("body", "任何一方违约致使合同目的不能实现的，应赔偿对方直接损失。"),
            ("blank", ""),
            ("heading", "第六条 争议解决"),
            ("body", "协商不成的，任何一方均可向合同签订地人民法院提起诉讼。"),
            ("body", "Synthetic layout B sample with mixed Chinese and English text."),
            ("blank", ""),
            ("body", "甲方（盖章）：华云精密制造有限公司"),
            ("body", "乙方（盖章）：澄川技术服务有限公司"),
        ],
    ]


def _blocks003() -> list[list[tuple[str, str]]]:
    return [
        [
            ("title", "房屋租赁合同（SYN-C-003）"),
            ("blank", ""),
            ("note", "脚本合成的虚构合同（版式 C，单页），仅供 OCR 准确率测试。"),
            ("blank", ""),
            ("heading", "第一条 租赁双方"),
            ("body", "出租方（甲方）：林晚晴"),
            ("body", "承租方（乙方）：顾青山"),
            ("blank", ""),
            ("heading", "第二条 房屋情况"),
            ("body", "房屋位于星州市云栖区望山路88号3单元502室。"),
            ("body", "建筑面积七十六平方米，用途为居住。"),
            ("blank", ""),
            ("heading", "第三条 租金与押金"),
            ("body", "月租金为人民币叁仟元整（￥3,000.00），押金为两个月租金。"),
            ("body", "乙方应于每月五日前支付当月租金。"),
            ("blank", ""),
            ("heading", "第四条 租赁期限"),
            ("body", "自2026年5月1日起至2027年4月30日止。"),
            ("body", "Synthetic lease contract, layout C, for OCR testing."),
            ("blank", ""),
            ("body", "甲方（签字）：林晚晴    乙方（签字）：顾青山"),
        ],
    ]


SAMPLES: list[SampleSpec] = [
    SampleSpec(
        sample_id=SAMPLE_ID_001,
        prefix="synthetic_contract",
        font_candidates=[FONT_DIR / "simhei.ttf", FONT_DIR / "simkai.ttf", FONT_DIR / "simfang.ttf"],
        style_sizes={"title": 16.0, "heading": 12.0, "body": 10.5, "note": 9.5, "blank": 10.5},
        style_gaps={"title": 14.0, "heading": 10.0, "body": 7.0, "note": 6.0, "blank": 7.0},
        margin_x=56, top_y=84, scan_dpi=150,
        pages=_blocks001(),
        language="zh为主，含英文行",
        expected_fields={
            "party_a": "星河科技有限公司",
            "party_b": "明澈软件开发有限公司",
            "total_amount_text": "人民币壹拾万元整（￥100,000.00）",
            "total_amount_numeric": 100000.00,
            "sign_date": "2026年1月30日",
            "performance_period": "2026年2月1日至2026年6月30日",
            "prepayment": {"ratio": "30%", "trigger": "本合同签订后五个工作日内"},
            "final_payment": {
                "ratio": "70%",
                "trigger": "验收合格后十个工作日内",
                "depends_on_clause": "第五条 验收",
            },
        },
        qa_samples=[
            {"question": "尾款何时支付？",
             "expected_answer_summary": "验收合格后十个工作日内支付剩余70%尾款",
             "evidence_quote": "6.2 尾款：验收合格后十个工作日内，甲方向乙方支付剩余70%的尾款。",
             "evidence_page": 1},
            {"question": "合同双方是谁？",
             "expected_answer_summary": "甲方星河科技有限公司，乙方明澈软件开发有限公司",
             "evidence_quote": "甲方（委托方）：星河科技有限公司",
             "evidence_page": 0},
            {"question": "合同总价款是多少？",
             "expected_answer_summary": "人民币壹拾万元整（￥100,000.00）",
             "evidence_quote": "本合同总价款为人民币壹拾万元整（￥100,000.00）。",
             "evidence_page": 0},
            {"question": "预付款什么时候支付？",
             "expected_answer_summary": "本合同签订后五个工作日内支付30%",
             "evidence_quote": "6.1 预付款：本合同签订后五个工作日内，甲方向乙方支付合同总价款的30%。",
             "evidence_page": 1},
            {"question": "合同签署日期是什么时候？",
             "expected_answer_summary": "2026年1月30日",
             "evidence_quote": "签署日期：2026年1月30日",
             "evidence_page": 0},
            {"question": "付款需要满足什么条件？",
             "expected_answer_summary": "尾款支付需要验收合格",
             "evidence_quote": "验收合格以甲方书面确认为准。",
             "evidence_page": 1},
        ],
        notes="虚构合同样本，仅用于开发测试；不含任何真实合同内容。",
    ),
    SampleSpec(
        sample_id=SAMPLE_ID_002,
        prefix="synthetic_contract_002",
        font_candidates=[FONT_DIR / "simkai.ttf", FONT_DIR / "simhei.ttf"],
        style_sizes={"title": 15.0, "heading": 13.0, "body": 12.0, "note": 11.0, "blank": 12.0},
        style_gaps={"title": 13.0, "heading": 11.0, "body": 10.0, "note": 9.0, "blank": 10.0},
        margin_x=64, top_y=92, scan_dpi=160,
        pages=_blocks002(),
        language="zh为主，含英文行",
        expected_fields={
            "party_a": "华云精密制造有限公司",
            "party_b": "澄川技术服务有限公司",
            "total_amount_text": "人民币伍万元整（￥50,000.00）",
            "total_amount_numeric": 50000.00,
            "performance_period": "2026年3月15日至2027年3月14日",
            "payment": {"cycle": "季度结算", "ratio": "25%",
                        "trigger": "每季度首月十日内支付上季度的25%"},
            "penalty": "每逾期一日按未付金额的万分之五支付违约金",
        },
        qa_samples=[
            {"question": "服务费如何结算？",
             "expected_answer_summary": "按季度结算，每季度首月十日内支付上季度的25%",
             "evidence_quote": "4.1 服务费按季度结算，每季度首月十日内支付上季度的25%。",
             "evidence_page": 1},
            {"question": "合同双方是谁？",
             "expected_answer_summary": "甲方华云精密制造有限公司，乙方澄川技术服务有限公司",
             "evidence_quote": "甲方（委托方）：华云精密制造有限公司",
             "evidence_page": 0},
            {"question": "逾期付款有什么后果？",
             "expected_answer_summary": "每逾期一日按未付金额的万分之五支付违约金",
             "evidence_quote": "4.2 逾期付款的，每逾期一日按未付金额的万分之五支付违约金。",
             "evidence_page": 1},
        ],
        notes="版式 B（楷体、12pt、160 DPI），阶段 2 OCR 准确率测试新增样本。",
    ),
    SampleSpec(
        sample_id=SAMPLE_ID_003,
        prefix="synthetic_contract_003",
        font_candidates=[FONT_DIR / "simfang.ttf", FONT_DIR / "simhei.ttf"],
        style_sizes={"title": 14.0, "heading": 11.5, "body": 10.0, "note": 9.0, "blank": 10.0},
        style_gaps={"title": 12.0, "heading": 10.0, "body": 8.0, "note": 7.0, "blank": 8.0},
        margin_x=48, top_y=80, scan_dpi=170,
        pages=_blocks003(),
        language="zh为主，含英文行",
        expected_fields={
            "lessor": "林晚晴",
            "lessee": "顾青山",
            "premises": "星州市云栖区望山路88号3单元502室",
            "monthly_rent_text": "人民币叁仟元整（￥3,000.00）",
            "monthly_rent_numeric": 3000.00,
            "deposit": "两个月租金",
            "payment_day": "每月五日前",
            "lease_period": "2026年5月1日至2027年4月30日",
        },
        qa_samples=[
            {"question": "月租金是多少？",
             "expected_answer_summary": "人民币叁仟元整（￥3,000.00）",
             "evidence_quote": "月租金为人民币叁仟元整（￥3,000.00），押金为两个月租金。",
             "evidence_page": 0},
            {"question": "租金什么时候支付？",
             "expected_answer_summary": "每月五日前支付当月租金",
             "evidence_quote": "乙方应于每月五日前支付当月租金。",
             "evidence_page": 0},
            {"question": "押金是多少？",
             "expected_answer_summary": "两个月租金",
             "evidence_quote": "月租金为人民币叁仟元整（￥3,000.00），押金为两个月租金。",
             "evidence_page": 0},
        ],
        notes="版式 C（仿宋、10pt、170 DPI、单页），阶段 2 OCR 准确率测试新增样本。",
    ),
]


def _resolve_font(spec: SampleSpec) -> tuple[str, str | None]:
    """返回 (fontname, fontfile)。无可用系统字体时退回 PyMuPDF 内置 CJK 字体。"""
    for candidate in spec.font_candidates:
        if candidate.is_file():
            return "synth-cjk", str(candidate)
    return "china-s", None  # PyMuPDF 内置 Droid Sans Fallback（简体中文）


def _page_text(blocks: list[tuple[str, str]]) -> str:
    """真值全文：与插入行一一对应（空行仅产生换行间距，不产生额外空文本行）。"""
    return "\n".join(text for _, text in blocks if text)


def _load_font(fontname: str, fontfile: str | None) -> "pymupdf.Font":
    if fontfile:
        return pymupdf.Font(fontfile=fontfile)
    return pymupdf.Font(fontname)


def _draw_page(page: pymupdf.Page, blocks: list[tuple[str, str]], spec: SampleSpec,
               fontname: str, fontfile: str | None, font: "pymupdf.Font") -> None:
    y = spec.top_y
    for style, text in blocks:
        size = spec.style_sizes[style]
        if style == "title":
            width = font.text_length(text, fontsize=size)
            x = max(spec.margin_x, (page.rect.width - width) / 2)
            page.insert_text(pymupdf.Point(x, y), text, fontname=fontname, fontfile=fontfile, fontsize=size)
        elif style != "blank":
            page.insert_text(
                pymupdf.Point(spec.margin_x, y), text, fontname=fontname, fontfile=fontfile, fontsize=size
            )
        y += size + spec.style_gaps[style]


def _fixed_metadata(title: str) -> dict[str, str]:
    return {
        "title": title,
        "producer": "ocr-agent-contract stage2",
        "creator": "scripts/make_synthetic_samples.py",
        "creationDate": FIXED_META_DATE,
        "modDate": FIXED_META_DATE,
    }


def build_native(spec: SampleSpec, path: Path, fontname: str, fontfile: str | None) -> None:
    doc = pymupdf.open()
    font = _load_font(fontname, fontfile)
    for blocks in spec.pages:
        page = doc.new_page(width=A4[0], height=A4[1])
        _draw_page(page, blocks, spec, fontname, fontfile, font)
    doc.set_metadata(_fixed_metadata(f"{spec.sample_id} 原生样本"))
    doc.save(str(path), deflate=True)
    doc.close()


def build_scanned(native_path: Path, path: Path, dpi: int) -> None:
    """把原生 PDF 逐页渲染为位图，重建为纯图像 PDF（无文字层）。"""
    src = pymupdf.open(str(native_path))
    out = pymupdf.open()
    for page in src:
        pix = page.get_pixmap(dpi=dpi)
        new_page = out.new_page(width=page.rect.width, height=page.rect.height)
        new_page.insert_image(new_page.rect, pixmap=pix)
    out.set_metadata(_fixed_metadata("scanned sample"))
    out.save(str(path), deflate=True)
    out.close()
    src.close()


def build_ground_truth(spec: SampleSpec, path: Path, fontname: str,
                       fontfile: str | None) -> None:
    payload = {
        "schema_version": "1.0",
        "sample_id": spec.sample_id,
        "kind": "synthetic_contract",
        "synthetic": True,
        "language": spec.language,
        "generator": "scripts/make_synthetic_samples.py",
        "font": {"name": fontname, "file": fontfile},
        "scan_render_dpi": spec.scan_dpi,
        "files": {
            "native": f"{spec.prefix}_native.pdf",
            "scanned": f"{spec.prefix}_scanned.pdf",
        },
        "page_count": len(spec.pages),
        "pages": [
            {"index": index, "full_text": _page_text(blocks)}
            for index, blocks in enumerate(spec.pages)
        ],
        "expected_fields": spec.expected_fields,
        "qa_samples": spec.qa_samples,
        "notes": spec.notes,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def generate_sample(spec: SampleSpec, out_dir: Path) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    native_path = out_dir / f"{spec.prefix}_native.pdf"
    scanned_path = out_dir / f"{spec.prefix}_scanned.pdf"
    truth_path = out_dir / f"{spec.prefix}_ground_truth.json"

    fontname, fontfile = _resolve_font(spec)
    build_native(spec, native_path, fontname, fontfile)
    build_scanned(native_path, scanned_path, spec.scan_dpi)
    build_ground_truth(spec, truth_path, fontname, fontfile)

    # 自检：原生版必须能读回真值全部行（防字形缺失静默变乱码）；
    # 扫描版必须没有可直接提取的文字层。
    native = pymupdf.open(str(native_path))
    native_text = "\n".join(p.get_text("text") for p in native)
    scanned = pymupdf.open(str(scanned_path))
    scanned_text = "".join(p.get_text("text") for p in scanned).strip()
    native.close()
    scanned.close()

    def _squash(text: str) -> str:
        return "".join(text.split())

    squashed_native = _squash(native_text)
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    missing_lines = [
        line
        for page_truth in truth["pages"]
        for line in page_truth["full_text"].splitlines()
        if _squash(line) not in squashed_native
    ]
    checks = {
        "native_page_count": len(spec.pages),
        "truth_lines_recoverable": not missing_lines,
        "scanned_text_layer_empty": scanned_text == "",
    }
    if missing_lines:
        checks["missing_lines"] = missing_lines
    if not (checks["truth_lines_recoverable"] and checks["scanned_text_layer_empty"]):
        raise RuntimeError(f"{spec.sample_id} 合成样本自检失败: {checks}")
    return checks


def generate(out_dir: Path, sample_ids: list[str] | None = None) -> dict[str, dict[str, object]]:
    selected = [s for s in SAMPLES if sample_ids is None or s.sample_id in sample_ids]
    if not selected:
        raise SystemExit(f"未匹配到样本: {sample_ids}")
    results: dict[str, dict[str, object]] = {}
    for spec in selected:
        results[spec.sample_id] = generate_sample(spec, out_dir)
        print(f"{spec.sample_id}: {results[spec.sample_id]}", flush=True)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="生成合成合同样本（原生/扫描/真值）")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "tests" / "fixtures",
        help="输出目录（默认 tests/fixtures）",
    )
    parser.add_argument(
        "--sample", action="append", default=None,
        help="只生成指定样本 ID（可多次给出）；缺省生成全部",
    )
    args = parser.parse_args()
    generate(args.out, args.sample)
    print(f"生成完成 -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
