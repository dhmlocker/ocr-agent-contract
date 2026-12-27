"""任务包2 · 阶段A：解析质量基线（云端 MinerU 解析 + 离线重放度量）。

子命令：
  parse <pdf> ...   导入并云端解析（同 SHA 已有 mineru 运行则跳过，--force 重跑）
  measure           离线重放数据目录内全部解析运行 → outputs/t2_baseline/metrics.json
  coords            离线核实坐标语义（MinerU content_list/layout、DeepSeek det）
  report            metrics.json + coords.json → outputs/t2_baseline/baseline.md

安全与边界：
- 不打印、不写盘任何合同正文；报告只含聚合数字与 SHA-256 前 16 位；
- 解析产物写入应用数据目录（%LOCALAPPDATA%\\ocr-agent-contract，不在 Git 内），
  历史 ParseRun 一律不覆盖；
- measure/coords/report 纯离线重放，零网络请求；只有 parse 会发云端请求。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import pymupdf  # noqa: E402

from ocr_agent import config, db  # noqa: E402
from ocr_agent.evaluation.cer import aggregate_cer, compute_cer  # noqa: E402
from ocr_agent.parsing.cloud.deepseek_ocr import parse_html_table  # noqa: E402
from ocr_agent.parsing.cloud.mineru_ocr import (  # noqa: E402
    MineruClient,
    content_list_to_pages,
)
from ocr_agent.parsing.models import validate_ir_dict  # noqa: E402
from ocr_agent.parsing.runner import (  # noqa: E402
    CLOUD_ENGINE_MINERU,
    ParsingError,
    parse_pdf,
)

OUT_DIR = REPO_ROOT / "outputs" / "t2_baseline"
FIXTURES = REPO_ROOT / "tests" / "fixtures"
DET_RE = re.compile(r"<\|det\|>\s*(\[\[.*?\]\])", flags=re.S)


# ---------------------------------------------------------------------------
# parse：导入 + 云端解析


def import_pdf(path: Path) -> tuple[str, str, str, int]:
    """导入 PDF（内容寻址，重复导入返回已有文档）。返回 (doc_id, sha, 状态, 页数)。"""
    payload = path.read_bytes()
    sha = hashlib.sha256(payload).hexdigest()
    with db.session(config.db_path()) as conn:
        existing = db.get_document_by_sha(conn, sha)
    if existing is not None:
        return existing["id"], sha, "exists", int(existing["page_count"] or 0)
    with pymupdf.open(stream=payload, filetype="pdf") as doc:
        if doc.needs_pass:
            raise SystemExit(f"加密 PDF，跳过: {path.name}")
        page_count = doc.page_count
    rel = f"documents/{sha}.pdf"
    target = config.data_dir() / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, target)
    doc_id = f"doc-{uuid.uuid4().hex[:12]}"
    with db.session(config.db_path()) as conn:
        db.insert_document(conn, doc_id=doc_id, sha256=sha, original_name=path.name,
                           storage_rel_path=rel, page_count=page_count,
                           size_bytes=len(payload))
    return doc_id, sha, "imported", page_count


def existing_mineru_run(doc_id: str) -> str | None:
    with db.session(config.db_path()) as conn:
        runs = db.list_parse_runs(conn, doc_id)
    for run in runs:
        if str(run["engine"]).startswith(CLOUD_ENGINE_MINERU) and run.get("ir_artifact"):
            return str(run["id"])
    return None


def _consent(request) -> bool:
    """本轮云端外发已由项目负责人授权（MinerU 免费额度）；只记录范围，不回显正文。"""
    print("  [授权] " + " | ".join([
        request.provider, f"{request.pages_count} 页", request.purpose]))
    return True


def cmd_parse(paths: list[str], *, force: bool, engine: str) -> int:
    db.init_db(config.db_path())
    log_path = OUT_DIR / "parse_log.jsonl"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failures = 0
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            print(f"[跳过] 文件不存在: {path}")
            failures += 1
            continue
        doc_id, sha, state, page_count = import_pdf(path)
        print(f"[{sha[:16]}] {path.name} 页数={page_count} 导入={state}")
        if not force:
            run_id = existing_mineru_run(doc_id) if engine == "mineru" else None
            if run_id:
                print(f"  已有 {engine} 解析运行 {run_id}，跳过（--force 可重跑）")
                continue
        started = time.perf_counter()
        entry = {"sha16": sha[:16], "name_len": len(path.name), "pages": page_count,
                 "engine": engine, "started_at": datetime.now().isoformat(timespec="seconds")}
        try:
            run = parse_pdf(doc_id, engine=engine, consent_callback=_consent)
        except ParsingError as exc:
            failures += 1
            entry.update(ok=False, code=exc.code, message=exc.message,
                         seconds=round(time.perf_counter() - started, 1))
            print(f"  [失败] {exc.code}: {exc.message}")
        else:
            entry.update(ok=True, run_id=run.id, status=run.status,
                         failed_pages=run.failed_pages,
                         seconds=round(time.perf_counter() - started, 1))
            print(f"  [完成] run={run.id} status={run.status} "
                  f"失败页={run.failed_pages} 用时={entry['seconds']}s")
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return 1 if failures else 0


# ---------------------------------------------------------------------------
# measure：离线重放度量（零网络）


def _load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _truth_for(original_name: str) -> dict | None:
    """合成样本真值（仅 tests/fixtures 内的合成件；真实合同无真值 → None）。"""
    stem = original_name.replace("_native.pdf", "").replace("_scanned.pdf", "")
    candidate = FIXTURES / f"{stem}_ground_truth.json"
    return _load_json(candidate) if candidate.is_file() else None


def _table_metrics(parsed: dict) -> dict:
    cells = parsed.get("cells") or []
    empty = sum(1 for c in cells if not str(c.get("text", "")).strip())
    merged = sum(1 for c in cells
                 if int(c.get("row_span", 1)) > 1 or int(c.get("col_span", 1)) > 1)
    return {"rows": parsed.get("rows"), "columns": parsed.get("columns"),
            "cells": len(cells), "empty_cells": empty, "merged_cells": merged}


def _coordinate_summary(raw_doc: dict) -> dict:
    """raw.json 里的坐标核实结论（修改前的旧运行没有该字段 → absent）。"""
    check = raw_doc.get("coordinate_check") or {}
    if not check:
        return {"status": "absent", "space": None,
                "note": "该运行发生在坐标核实上线前，来源一律 page_only"}
    summary = {}
    for engine, info in check.items():
        summary[engine] = {
            "status": info.get("status"),
            "space": info.get("space"),
            "pages": info.get("pages"),
            "pages_verified": info.get("pages_verified"),
            "reason": info.get("reason"),
            "items": info.get("items"),
            "in_bounds": info.get("in_bounds"),
            "layout_checked": info.get("layout_checked"),
            "layout_matched": info.get("layout_matched"),
        }
    return summary


def measure_run(record: dict, document: dict) -> dict:
    """单次解析运行的离线度量：四层归因（OCR 原始 / Adapter / IR / 展示）。"""
    run_dir = Path(record["raw_artifact"]).parent
    ir = _load_json(run_dir / "ir.json") if record.get("ir_artifact") else None
    ocr_raw = _load_json(run_dir / "ocr_raw.json") or {}
    raw_doc = _load_json(run_dir / "raw.json") or {}
    engine = str(record["engine"])

    metrics: dict = {
        "run_id": record["id"],
        "sha16": document["sha256"][:16],
        "synthetic": bool(_truth_for(document["original_name"])),
        "engine": engine,
        "status": record["status"],
        "requested_pages": len(json.loads(record["requested_pages"] or "[]")),
        "created_at": record["created_at"],
    }

    # ---- IR 层 ----
    if ir is None:
        metrics["ir"] = {"available": False}
        return metrics
    problems = validate_ir_dict(ir)
    nodes = ir.get("nodes") or []
    sources = ir.get("sources") or []
    tables = ir.get("tables") or []
    page_index_by_source = {s["id"]: s["page"] for s in sources}
    per_page_chars: Counter = Counter()
    for node in nodes:
        page = page_index_by_source.get(node["source_ids"][0])
        per_page_chars[page] += len(node.get("text") or "")
    metrics["ir"] = {
        "available": True,
        "validation_problems": problems[:5],
        "pages": len(ir.get("pages") or []),
        "page_statuses": dict(Counter(p["status"] for p in ir.get("pages") or [])),
        "text_origins": dict(Counter(p.get("text_origin", "native")
                                     for p in ir.get("pages") or [])),
        "pages_with_notes": sum(1 for p in ir.get("pages") or [] if p.get("notes")),
        "nodes": len(nodes),
        "node_types": dict(Counter(n["type"] for n in nodes)),
        "sources": len(sources),
        "precision": dict(Counter(s["precision"] for s in sources)),
        "sources_with_bbox": sum(1 for s in sources if s.get("bbox")),
        "tables": len(tables),
        "table_cells": sum(len(t.get("cells") or []) for t in tables),
        "table_empty_cells": sum(1 for t in tables for c in (t.get("cells") or [])
                                 if not str(c.get("text", "")).strip()),
        "table_merged_cells": sum(1 for t in tables for c in (t.get("cells") or [])
                                  if int(c.get("row_span", 1)) > 1
                                  or int(c.get("col_span", 1)) > 1),
        "table_structure": dict(Counter(t.get("structure", "verified")
                                        for t in tables)),
        "table_notes": sum(1 for t in tables if t.get("notes")),
        "chars_total": sum(per_page_chars.values()),
        "pages_with_zero_chars": sorted(
            p["index"] for p in (ir.get("pages") or [])
            if p["status"] == "ok" and per_page_chars.get(p["index"], 0) == 0),
        "multi_source_nodes": sum(1 for n in nodes if len(n["source_ids"]) > 1),
    }
    metrics["coordinate"] = _coordinate_summary(raw_doc)
    metrics["content_check"] = (raw_doc.get("content_check") or {})

    # ---- OCR 原始层 / Adapter 层 ----
    if engine.startswith("mineru"):
        content_list = ocr_raw.get("content_list") or []
        types = Counter(item.get("type") for item in content_list if isinstance(item, dict))
        raw_tables = [i for i in content_list
                      if isinstance(i, dict) and i.get("type") == "table"]
        parsed_ok = parsed_bad = 0
        raw_table_cells = raw_table_empty = 0
        for item in raw_tables:
            parsed = parse_html_table(item.get("table_body") or "")
            if parsed is None:
                parsed_bad += 1
                continue
            parsed_ok += 1
            info = _table_metrics(parsed)
            raw_table_cells += info["cells"]
            raw_table_empty += info["empty_cells"]
        with_bbox = sum(1 for i in content_list
                        if isinstance(i, dict) and isinstance(i.get("bbox"), list))
        blocks = ocr_raw.get("blocks") or {}
        metrics["raw"] = {
            "engine": "mineru",
            "batch_id": ocr_raw.get("batch_id"),
            "model_version": ocr_raw.get("model_version"),
            "content_list_items": len(content_list),
            "item_types": dict(types),
            "items_with_bbox": with_bbox,
            "full_md_chars": len(ocr_raw.get("full_md") or ""),
            "pages_in_blocks": len(blocks),
        }
        metrics["adapter"] = {
            "raw_tables": len(raw_tables),
            "raw_tables_parsed": parsed_ok,
            "raw_tables_unparsable": parsed_bad,
            "raw_table_cells": raw_table_cells,
            "raw_table_empty_cells": raw_table_empty,
            "ir_tables": len(tables),
            "blocks_dropped_no_text": sum(
                1 for i in content_list
                if isinstance(i, dict) and i.get("type") == "text"
                and not str(i.get("text") or "").strip()),
            "types_not_carried": sorted(
                t for t in types
                if t not in ("text", "table", "equation", "image", "chart")),
        }
        metrics["coords"] = measure_mineru_coords(run_dir, content_list, ir)
    elif engine.startswith("deepseek"):
        pages = ocr_raw.get("pages") or []
        det_total = 0
        det_values: list[int] = []
        html_tables = md_tables = headings = bullets = 0
        for page in pages:
            content = page.get("content") or ""
            dets = DET_RE.findall(content)
            det_total += len(dets)
            for det in dets:
                det_values.extend(int(v) for v in re.findall(r"-?\d+", det))
            html_tables += content.count("<table")
            md_tables += len([ln for ln in content.splitlines()
                              if ln.strip().startswith("|")])
            headings += len(re.findall(r"^#{1,6}\s", content, flags=re.M))
            bullets += len(re.findall(r"^\s*[-*•]\s", content, flags=re.M))
        metrics["raw"] = {
            "engine": "deepseek",
            "pages_ok": sum(1 for p in pages if p.get("status") == "ok"),
            "det_markers": det_total,
            "det_min": min(det_values) if det_values else None,
            "det_max": max(det_values) if det_values else None,
            "html_tables": html_tables,
            "markdown_table_lines": md_tables,
            "markdown_headings": headings,
            "bullet_lines": bullets,
        }
        metrics["adapter"] = {
            "det_markers": det_total,
            "det_used_as_bbox": metrics["ir"]["sources_with_bbox"],
            "raw_tables": html_tables,
            "ir_tables": len(tables),
        }

    # ---- 文字准确性（仅合成样本有真值）----
    truth = _truth_for(document["original_name"])
    if truth:
        items = []
        page_text = {}
        for node in nodes:
            page = page_index_by_source.get(node["source_ids"][0])
            page_text.setdefault(page, []).append(node.get("text") or "")
        for page in truth.get("pages") or []:
            reference = page.get("full_text") or ""
            hypothesis = "\n".join(page_text.get(page.get("index"), []))
            items.append((reference, hypothesis))
        result = aggregate_cer(items)
        metrics["accuracy"] = {
            "has_truth": True,
            "cer": round(result.cer, 4),
            "ref_chars": result.ref_chars,
            "pages": len(items),
            "per_page_cer": [round(compute_cer(r, h).cer, 4) for r, h in items],
        }
    else:
        metrics["accuracy"] = {"has_truth": False,
                               "note": "真实/公开样本无人工真值，文字准确性未验证"}
    return metrics


def measure_mineru_coords(run_dir: Path, content_list: list, ir: dict) -> dict:
    """坐标语义离线核实：content_list bbox 与 layout.json page_size 的关系。"""
    layout = None
    for candidate in sorted(run_dir.rglob("layout.json")):
        layout = _load_json(candidate)
        if layout:
            break
    page_sizes: dict[int, list[float]] = {}
    if isinstance(layout, dict):
        for page in layout.get("pdf_info") or []:
            if isinstance(page.get("page_size"), list):
                page_sizes[int(page.get("page_idx", -1))] = page["page_size"]
    ir_pages = {p["index"]: (p["width_pt"], p["height_pt"]) for p in ir.get("pages") or []}

    scale_x: list[float] = []
    scale_y: list[float] = []
    inside_pt = inside_overflow = 0
    pages_seen: set[int] = set()
    for item in content_list:
        if not isinstance(item, dict) or not isinstance(item.get("bbox"), list):
            continue
        bbox = item["bbox"]
        if len(bbox) != 4:
            continue
        page_idx = item.get("page_idx")
        size = page_sizes.get(page_idx) or ir_pages.get(page_idx)
        if not size:
            continue
        pages_seen.add(page_idx)
        width, height = float(size[0]), float(size[1])
        x0, y0, x1, y1 = (float(v) for v in bbox)
        if width <= 0 or height <= 0:
            continue
        if x1 <= width * 1.02 and y1 <= height * 1.02:
            inside_pt += 1
        else:
            inside_overflow += 1
        scale_x.append(x1 / width)
        scale_y.append(y1 / height)

    def _stats(values: list[float]) -> dict | None:
        if not values:
            return None
        ordered = sorted(values)
        return {"min": round(ordered[0], 3),
                "median": round(ordered[len(ordered) // 2], 3),
                "max": round(ordered[-1], 3)}

    return {
        "layout_json_found": layout is not None,
        "page_sizes_from_layout": len(page_sizes),
        "page_sizes_from_ir": len(ir_pages),
        "pages_with_bbox": len(pages_seen),
        "bbox_items": len(scale_x),
        "fits_page_pt": inside_pt,
        "exceeds_page_pt": inside_overflow,
        "ratio_x1_over_width": _stats(scale_x),
        "ratio_y1_over_height": _stats(scale_y),
    }


def cmd_measure() -> int:
    db.init_db(config.db_path())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with db.session(config.db_path()) as conn:
        documents = {d["id"]: d for d in db.list_documents(conn)}
        runs = [dict(r) for r in conn.execute(
            "SELECT * FROM parse_runs ORDER BY created_at").fetchall()]
    results = []
    for record in runs:
        document = documents.get(record["document_id"])
        if document is None:
            continue
        results.append(measure_run(record, document))
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "data_dir": str(config.data_dir()),
        "runs": results,
    }
    path = OUT_DIR / "metrics.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"度量 {len(results)} 次解析运行 → {path}")
    for item in results:
        ir = item.get("ir") or {}
        print(f"  {item['sha16']} {item['engine'][:22]:22} status={item['status']:9} "
              f"nodes={ir.get('nodes')} tables={ir.get('tables')} "
              f"bbox={ir.get('sources_with_bbox')}/{ir.get('sources')} "
              f"cer={item.get('accuracy', {}).get('cer')}")
    return 0


# ---------------------------------------------------------------------------
# coords：坐标语义专项（含跨引擎与旋转/裁剪影响）


def cmd_coords() -> int:
    db.init_db(config.db_path())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with db.session(config.db_path()) as conn:
        documents = {d["id"]: d for d in db.list_documents(conn)}
        runs = [dict(r) for r in conn.execute("SELECT * FROM parse_runs").fetchall()]
    report = {"generated_at": datetime.now().isoformat(timespec="seconds"), "runs": []}
    for record in runs:
        document = documents.get(record["document_id"])
        if document is None or not record.get("ir_artifact"):
            continue
        run_dir = Path(record["raw_artifact"]).parent
        ir = _load_json(run_dir / "ir.json") or {}
        ocr_raw = _load_json(run_dir / "ocr_raw.json") or {}
        entry = {"run_id": record["id"], "sha16": document["sha256"][:16],
                 "engine": record["engine"]}
        if str(record["engine"]).startswith("mineru"):
            entry["mineru"] = measure_mineru_coords(
                run_dir, ocr_raw.get("content_list") or [], ir)
            entry["page_rotation"] = page_rotation(document)
        elif str(record["engine"]).startswith("deepseek"):
            pages = ocr_raw.get("pages") or []
            values = [int(v) for p in pages for det in DET_RE.findall(p.get("content") or "")
                      for v in re.findall(r"-?\d+", det)]
            entry["deepseek"] = {
                "pages": len(pages),
                "det_markers": len(values) // 4 if values else 0,
                "value_min": min(values) if values else None,
                "value_max": max(values) if values else None,
                "within_0_1000": bool(values) and all(0 <= v <= 1000 for v in values),
                "image_sizes": image_sizes(run_dir),
            }
        report["runs"].append(entry)
    path = OUT_DIR / "coords.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1)[:4000])
    print(f"\n→ {path}")
    return 0


def page_rotation(document: dict) -> dict:
    """PDF 页面旋转与内嵌图像铺满情况（坐标换算必须知道的几何信息）。"""
    path = config.data_dir() / document["storage_rel_path"]
    info: dict = {"rotations": {}, "image_coverage": {}}
    try:
        with pymupdf.open(str(path)) as pdf:
            for index in range(min(pdf.page_count, 8)):
                page = pdf[index]
                info["rotations"][str(index)] = int(page.rotation)
                area = abs(float(page.rect.width) * float(page.rect.height))
                best = 0.0
                for item in page.get_images(full=True):
                    for rect in page.get_image_rects(item):
                        if area > 0:
                            best = max(best, abs(rect.width * rect.height) / area)
                info["image_coverage"][str(index)] = round(best, 3)
                info.setdefault("page_size_pt", {})[str(index)] = [
                    round(float(page.rect.width), 1), round(float(page.rect.height), 1)]
            info["page_count"] = pdf.page_count
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def image_sizes(run_dir: Path) -> dict:
    """送云端识别的页面图像像素尺寸（坐标换算的分母，用 PyMuPDF 读，不引入新依赖）。"""
    sizes = {}
    images_dir = run_dir / "ocr_images"
    if not images_dir.is_dir():
        return sizes
    for path in sorted(images_dir.iterdir())[:6]:
        try:
            with pymupdf.open(str(path)) as doc:
                rect = doc[0].rect
                sizes[path.name] = [round(float(rect.width), 1), round(float(rect.height), 1)]
        except Exception:
            continue
    return sizes


# ---------------------------------------------------------------------------
# report


def cmd_report() -> int:
    metrics = _load_json(OUT_DIR / "metrics.json")
    coords = _load_json(OUT_DIR / "coords.json")
    before = _load_json(OUT_DIR / "metrics_before.json")
    if metrics is None:
        print("缺少 metrics.json，先运行 measure")
        return 1
    lines = ["# 任务包2 · 解析质量报告", "",
             f"> 生成时间：{metrics['generated_at']}　数据目录：`{metrics['data_dir']}`",
             "> 本报告只含聚合数字与 SHA-256 前 16 位，不含任何合同正文。", "",
             "## 1. 解析运行清单", "",
             "| SHA-256(16) | 引擎 | 状态 | 页 | 节点 | 表格 | 有坐标来源/总来源 | 坐标核实 | 空文字页 | CER |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for item in metrics["runs"]:
        ir = item.get("ir") or {}
        acc = item.get("accuracy") or {}
        lines.append("| {sha} | {eng} | {st} | {pg} | {nd} | {tb} | {bb}/{src} | {coord} | {zero} | {cer} |".format(
            sha=item["sha16"], eng=item["engine"], st=item["status"],
            pg=ir.get("pages"), nd=ir.get("nodes"), tb=ir.get("tables"),
            bb=ir.get("sources_with_bbox"), src=ir.get("sources"),
            coord=_coordinate_cell(item),
            zero=len(ir.get("pages_with_zero_chars") or []),
            cer=acc.get("cer", "未验证")))
    lines += ["", "## 2. 节点类型与精度分布", "",
              "> 文字来源（text_origin）为任务包2 新增字段；修改前的旧运行没有该字段，",
              "> 读取时按 native 兜底，仅表示「未记录」。", ""]
    for item in metrics["runs"]:
        ir = item.get("ir") or {}
        lines.append(f"- `{item['sha16']}` {item['engine']}: 类型 {ir.get('node_types')}；"
                     f"精度 {ir.get('precision')}；文字来源 {ir.get('text_origins')}；"
                     f"多来源节点 {ir.get('multi_source_nodes')}；有提示的页 {ir.get('pages_with_notes')}")
    lines += ["", "## 3. 表格：源级 vs 适配器级归因", ""]
    for item in metrics["runs"]:
        adapter = item.get("adapter") or {}
        raw = item.get("raw") or {}
        ir = item.get("ir") or {}
        lines.append(
            f"- `{item['sha16']}` {item['engine']}: 原始表格 {adapter.get('raw_tables', raw.get('html_tables'))}"
            f"（可结构化 {adapter.get('raw_tables_parsed')}／不可结构化 {adapter.get('raw_tables_unparsable')}）"
            f"→ IR 表格 {ir.get('tables')}（结构 {ir.get('table_structure')}，有质量提示 "
            f"{ir.get('table_notes')} 个）；单元格 {ir.get('table_cells')}"
            f"（空 {ir.get('table_empty_cells')}／合并 {ir.get('table_merged_cells')}）")
    lines += ["", "## 4. 适配器未丢失内容（IR 一致性）", ""]
    for item in metrics["runs"]:
        check = item.get("content_check") or {}
        pages = check.get("pages") or {}
        if not pages:
            lines.append(f"- `{item['sha16']}` {item['engine']}: 该运行未记录一致性检查")
            continue
        missing = check.get("missing_blocks")
        upstream = sum(info.get("upstream_blocks", 0) for info in pages.values())
        lines.append(f"- `{item['sha16']}` {item['engine']}: 上游块 {upstream} 个，"
                     f"未进入 IR {missing} 个，空块 {check.get('empty_blocks', 0)} 个")
    if coords:
        lines += ["", "## 5. 坐标语义核实（离线，依据原始产物）", "",
              "> 下表用**原始 bbox**（未换算）与页面尺寸比较：若大量取值超出页面尺寸，",
              "> 说明原始 bbox 不是页面单位（本样本实为 0–1000 网格）。", ""]
        for entry in coords["runs"]:
            if "mineru" in entry:
                m = entry["mineru"]
                lines.append(
                    f"- `{entry['sha16']}` mineru: layout.json={'有' if m['layout_json_found'] else '无'}"
                    f"，页尺寸来源 layout={m['page_sizes_from_layout']}/ir={m['page_sizes_from_ir']}"
                    f"，带 bbox 条目 {m['bbox_items']}，落在页面单位内 {m['fits_page_pt']}"
                    f"／超出 {m['exceeds_page_pt']}，x 比例 {m['ratio_x1_over_width']}"
                    f"，y 比例 {m['ratio_y1_over_height']}")
                rotation = (entry.get("page_rotation") or {}).get("rotations") or {}
                coverage = (entry.get("page_rotation") or {}).get("image_coverage") or {}
                lines.append(f"  - 页面旋转 {rotation}；内嵌图像面积占比 {coverage}")
            if "deepseek" in entry:
                d = entry["deepseek"]
                lines.append(
                    f"- `{entry['sha16']}` deepseek: det 标记 {d['det_markers']}"
                    f"，取值 {d['value_min']}–{d['value_max']}，全部落在 0–1000={d['within_0_1000']}"
                    f"，页面图像尺寸样本 {d['image_sizes']}")
    if before is not None:
        lines += ["", "## 6. 修改前后对照（同一批运行）", "",
                  "| SHA-256(16) | 引擎 | 修改前 有坐标来源/总来源 | 修改后 有坐标来源/总来源 | 修改前 表格结构 | 修改后 表格结构 |",
                  "|---|---|---|---|---|---|"]
        before_by_sha = {}
        for item in before.get("runs") or []:
            before_by_sha.setdefault(item["sha16"], item)
        for item in metrics["runs"]:
            old = before_by_sha.get(item["sha16"])
            ir_new = item.get("ir") or {}
            ir_old = (old or {}).get("ir") or {}
            lines.append(
                f"| {item['sha16']} | {item['engine']} | "
                f"{ir_old.get('sources_with_bbox', '-')}/{ir_old.get('sources', '-')} | "
                f"{ir_new.get('sources_with_bbox', '-')}/{ir_new.get('sources', '-')} | "
                f"{ir_old.get('table_structure', '未记录')} | "
                f"{ir_new.get('table_structure', '未记录')} |")
    path = OUT_DIR / "baseline.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"→ {path}")
    return 0


def _coordinate_cell(item: dict) -> str:
    coordinate = item.get("coordinate") or {}
    if coordinate.get("status") == "absent":
        return "未记录（旧运行）"
    parts = []
    for engine, info in coordinate.items():
        parts.append(f"{engine}:{info.get('status')}"
                     + (f"({info.get('space')})" if info.get("space") else ""))
    return "、".join(parts) or "-"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_parse = sub.add_parser("parse", help="导入并云端解析")
    p_parse.add_argument("paths", nargs="+")
    p_parse.add_argument("--force", action="store_true")
    p_parse.add_argument("--engine", default="mineru", choices=["mineru", "deepseek"])
    sub.add_parser("measure", help="离线重放度量")
    sub.add_parser("coords", help="坐标语义专项核实")
    sub.add_parser("report", help="生成基线报告")
    args = parser.parse_args()
    if args.command == "parse":
        return cmd_parse(args.paths, force=args.force, engine=args.engine)
    if args.command == "measure":
        return cmd_measure()
    if args.command == "coords":
        return cmd_coords()
    return cmd_report()


if __name__ == "__main__":
    sys.exit(main())
