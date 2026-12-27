"""OCR 引擎对比基准（阶段 2 · T2）。

对 3 份合成扫描 PDF 分别用 Tesseract 与 PaddleOCR **真实识别**：
- CER 用固定规则（src/ocr_agent/evaluation/cer.py，先于 OCR 确定）；
- 逐页/逐文件/总体 CER、初始化与推理耗时、子进程峰值内存；
- PaddleOCR 首次运行会下载 PP-OCRv5 mobile det/rec 模型（已获确认），
  缓存目录经 PADDLE_PDX_CACHE_HOME 指向 D 盘；报告同时核实 C 盘占用。

报告 JSON 写入 outputs/test_logs/；本脚本只读旧环境，不修改旧目录。
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ocr_agent.parsing import ocr_engine
from ocr_agent.evaluation.cer import aggregate_cer, compute_cer

FIXTURES = REPO_ROOT / "tests" / "fixtures"
OUT_DIR = REPO_ROOT / "outputs" / "test_logs"

SAMPLES = [
    ("SYN-C-001", "synthetic_contract_scanned.pdf", "synthetic_contract_ground_truth.json"),
    ("SYN-C-002", "synthetic_contract_002_scanned.pdf", "synthetic_contract_002_ground_truth.json"),
    ("SYN-C-003", "synthetic_contract_003_scanned.pdf", "synthetic_contract_003_ground_truth.json"),
]

_CER_RULE = "NFKC+lower+去空白 归一化；CER=编辑距离/真值长度"


def _dir_size_mb(path: Path) -> float | None:
    if not path.is_dir():
        return None
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / (1024 * 1024), 1)


def _line_sort_key(line):
    poly = line.poly or [[0, 0]]
    return (min(p[1] for p in poly), min(p[0] for p in poly))


def main() -> int:
    cfg = ocr_engine.load_ocr_config()
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "cer_rule": _CER_RULE,
        "threshold": 0.10,
        "engines": {},
    }

    for engine_id in ("tesseract", "paddleocr"):
        entry: dict = {"files": {}, "available": True}
        try:
            all_items: list[tuple[str | None, str | None]] = []
            wall_total = 0.0
            peaks: list[int] = []
            versions = None
            for sample_id, scanned_name, truth_name in SAMPLES:
                truth = json.loads((FIXTURES / truth_name).read_text(encoding="utf-8"))
                scanned = FIXTURES / scanned_name
                with tempfile.TemporaryDirectory(prefix=f"ocr_bm_{engine_id}_") as tmp:
                    images = [
                        ocr_engine.extract_page_image(scanned, p["index"], Path(tmp))
                        for p in truth["pages"]
                    ]
                    start = time.perf_counter()
                    result = ocr_engine.run_ocr(images, cfg, engine_id)
                    wall = time.perf_counter() - start
                wall_total += wall
                if result.memory_peak_bytes:
                    peaks.append(result.memory_peak_bytes)
                versions = result.engine_version

                file_entry: dict = {"pages": [], "cer": None}
                page_items: list[tuple[str | None, str | None]] = []
                for truth_page in truth["pages"]:
                    page_result = next(
                        (p for p in result.pages if p.page_index == truth_page["index"]),
                        None)
                    if page_result is None or page_result.status != "ok":
                        file_entry["pages"].append({
                            "index": truth_page["index"], "status": "failed",
                            "error": page_result.error if page_result else "无结果",
                            "cer": None,
                        })
                        continue
                    hypothesis = "\n".join(
                        line.text for line in sorted(page_result.lines, key=_line_sort_key))
                    cer = compute_cer(truth_page["full_text"], hypothesis)
                    page_items.append((truth_page["full_text"], hypothesis))
                    file_entry["pages"].append({
                        "index": truth_page["index"], "status": "ok",
                        "cer": round(cer.cer, 4), "lines": len(page_result.lines),
                        "infer_seconds": page_result.infer_seconds,
                        "text_head": hypothesis[:60],
                    })
                file_entry["cer"] = round(aggregate_cer(page_items).cer, 4)
                all_items.extend(page_items)
                entry["files"][sample_id] = file_entry

            entry["overall_cer"] = round(aggregate_cer(all_items).cer, 4)
            entry["wall_seconds"] = round(wall_total, 1)
            entry["engine_version"] = versions
            entry["peak_memory_mb"] = (round(max(peaks) / (1024 * 1024), 1)
                                       if peaks else None)
            entry["pages_failed"] = sum(
                1 for f in entry["files"].values()
                for p in f["pages"] if p["status"] != "ok")
        except ocr_engine.OcrError as exc:
            entry["available"] = False
            entry["error"] = f"{exc.code}: {exc.message}"
        report["engines"][engine_id] = entry

    # 模型缓存与 C 盘占用核实
    report["paddle_cache_mb"] = _dir_size_mb(cfg.paddle_cache)
    report["c_home_paddlex_mb"] = _dir_size_mb(Path.home() / ".paddlex")
    report["c_home_paddleocr_mb"] = _dir_size_mb(Path.home() / ".paddleocr")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    json_path = OUT_DIR / f"阶段2T2引擎对比-{stamp}.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                         encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=1))
    print(f"\n报告: {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
