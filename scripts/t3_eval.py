"""任务包3 评测：对参考案例比较规则与"规则+大模型"的抽取效果（可复现）。

参考案例（cases）字段：
  id               案例编号
  fixture | doc_sha16   样本来源（fixtures 文件名 或 真实合同 SHA-256 前 16 位）
  expect           "value"（应抽到某值）| "not_supported"（不应给出确定性结论）
  match            用于定位条目/字段的关键词（key/display_name/value 任一包含）
  value            期望值（expect=value 时必填，按归一化包含匹配）
  category         可选：basic/payment/clause

用法：
  uv run python scripts/t3_eval.py --mode rule
  uv run python scripts/t3_eval.py --mode llm --allow-cloud     # 会真实调用模型
  uv run python scripts/t3_eval.py --mode rule --ensure-fixtures

说明：
- 默认只做离线规则评测；``--allow-cloud`` 是本次运行的外发许可（CLI 显式授权），
  运行前会打印服务商/模型/候选字符量/调用上限；不写任何密钥到文件；
- 报告只写入 ``outputs/t3_eval/``（默认不进 Git），不打印合同正文。
"""

from __future__ import annotations

import argparse
import hashlib
import os
import json
import sqlite3
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ocr_agent import config, db
from ocr_agent.analysis.clause_index import build_index_from_nodes
from ocr_agent.analysis.engine import (
    AnalyzeOptions,
    analyze_from_ir,
    item_family,
)
from ocr_agent.analysis.llm_extract import (
    analysis_llm_model,
    analysis_llm_provider,
    build_analysis_consent,
    describe_analysis_llm_call,
)
from ocr_agent.analysis.schema import AnalysisResult
from ocr_agent.analysis.verify import loose
from ocr_agent.parsing.runner import load_ir

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "outputs" / "t3_eval"
DEFAULT_CASES = [REPO_ROOT / "tests" / "fixtures" / "t3_eval_cases.json",
                 OUT_DIR / "cases_real.json"]


@dataclass
class CaseResult:
    case_id: str
    expect: str
    expected_value: str
    correct: bool
    detail: str


def _load_cases(paths: list[Path]) -> list[dict]:
    cases: list[dict] = []
    for path in paths:
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for item in data.get("cases") or []:
            item["_source"] = path.name
            cases.append(item)
    return cases


def _resolve_document(conn: sqlite3.Connection, case: dict) -> str | None:
    if case.get("doc_sha16"):
        row = conn.execute(
            "SELECT id FROM documents WHERE sha256 LIKE ?",
            (case["doc_sha16"] + "%",)).fetchone()
        return row["id"] if row else None
    fixture = case.get("fixture")
    if not fixture:
        return None
    path = REPO_ROOT / "tests" / "fixtures" / fixture
    if not path.is_file():
        return None
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    row = conn.execute("SELECT id FROM documents WHERE sha256=?",
                       (sha,)).fetchone()
    return row["id"] if row else None


CACHE_DIR = OUT_DIR / "cache"


def _cache_path(doc_id: str, run_id: str, mode: str) -> Path:
    model = analysis_llm_model().replace("/", "_") if mode == "llm" else "rule"
    return CACHE_DIR / f"{doc_id}_{run_id}_{mode}_{model}.json"


def _load_cached(doc_id: str, run_id: str, mode: str) -> AnalysisResult | None:
    path = _cache_path(doc_id, run_id, mode)
    if not path.is_file():
        return None
    try:
        return AnalysisResult.model_validate(
            json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        return None


def _save_cached(result: AnalysisResult, mode: str) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _cache_path(result.document_id, result.parse_run_id, mode).write_text(
        json.dumps(result.model_dump(), ensure_ascii=False, indent=1),
        encoding="utf-8")


def _ensure_fixtures(conn: sqlite3.Connection, fixtures: set[str]) -> None:
    """导入并（本地原生）解析缺失的合成样本，供评测使用（零网络）。"""
    import pymupdf

    from ocr_agent.parsing import parse_pdf

    for name in sorted(fixtures):
        path = REPO_ROOT / "tests" / "fixtures" / name
        if not path.is_file():
            continue
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        row = conn.execute("SELECT id FROM documents WHERE sha256=?",
                           (sha,)).fetchone()
        if row is not None:
            continue
        rel = f"documents/{sha}.pdf"
        target = config.data_dir() / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            page_count = pdf.page_count
        doc_id = f"doc-eval-{sha[:8]}"
        db.insert_document(conn, doc_id=doc_id, sha256=sha,
                           original_name=name, storage_rel_path=rel,
                           page_count=page_count, size_bytes=len(data))
        conn.commit()  # parse_pdf 使用独立会话，需先提交文档记录
        parse_pdf(doc_id)
        print(f"已导入并解析样本：{name}（{doc_id}）")


def _latest_run(conn: sqlite3.Connection, document_id: str) -> str | None:
    row = conn.execute(
        "SELECT id FROM parse_runs WHERE document_id=? AND ir_artifact IS NOT NULL "
        "ORDER BY created_at DESC LIMIT 1", (document_id,)).fetchone()
    return row["id"] if row else None


def _case_items(case: dict, result) -> list:
    """按 case 的匹配方式选条目：family（要素族）优先，否则关键词匹配。"""
    family = str(case.get("family") or "").strip()
    match = str(case.get("match") or "").strip()
    items = []
    for item in result.items:
        family_hit = bool(family) and item_family(item).startswith(family)
        keyword_hit = bool(match) and (match in item.key
                                       or match in (item.display_name or "")
                                       or match in (item.value or ""))
        if family_hit or keyword_hit:
            items.append(item)
    return items


def _evaluate_case(case: dict, result) -> CaseResult:
    match = str(case.get("match") or case.get("family") or "").strip()
    expected = str(case.get("value") or "").strip()
    if case.get("expect") == "not_supported":
        offenders = [item for item in _case_items(case, result)
                     if item.status == "supported"]
        return CaseResult(case["id"], "not_supported", match, not offenders,
                          "无确定性结论" if not offenders else
                          f"错误结论：{offenders[0].key}={offenders[0].value}")
    candidates = _case_items(case, result)
    for item in candidates:
        if item.value and loose(expected) and loose(expected) in loose(item.value):
            return CaseResult(case["id"], "value", expected, True,
                              f"{item.key}（第"
                              f"{(item.evidence[0].page_number + 1) if item.evidence else '?'}页）")
    # 值缺失但条目存在 → 记录实际状态，便于诊断
    if candidates:
        item = candidates[0]
        return CaseResult(case["id"], "value", expected, False,
                          f"实际 {item.key}={item.value!r} [{item.status}]")
    return CaseResult(case["id"], "value", expected, False, "未抽到相关字段")


def _render_report(summary: dict) -> str:
    lines = [f"# 任务包3 评测报告（{summary['mode']}）", "",
             f"> 生成时间：{summary['generated_at']}",
             f"> 模型：{summary['model'] or '未使用'}（{summary['provider'] or '-'}）",
             f"> 调用：{summary['calls']} 次 / {summary['tokens']} tokens",
             "> 报告只含案例结论与聚合指标，不含合同正文。", "",
             f"- 案例总数：{summary['total']}",
             f"- 判定正确：{summary['correct']}（正确率 {summary['accuracy']:.1%}）",
             f"- 期望存在且抽对：{summary['recall_hit']}/{summary['expect_value']}"
             f"（召回 {summary['recall']:.1%}）",
             f"- 错误确定结论：{summary['false_certain']}",
             ""]
    lines.append("| 案例 | 期望 | 结果 | 说明 |")
    lines.append("|---|---|---|---|")
    for item in summary["cases"]:
        lines.append(f"| {item['case_id']} | {item['expect']}"
                     f"{('=' + item['expected_value']) if item['expect'] == 'value' else ''} "
                     f"| {'✅' if item['correct'] else '❌'} | {item['detail']} |")
    if summary["coverage"]:
        lines += ["", "## 覆盖诊断", "",
                  f"- 页数：{summary['coverage'].get('pages_total')}，"
                  f"候选覆盖页：{len(summary['coverage'].get('pages_with_candidates') or [])}",
                  f"- 节点：{summary['coverage'].get('nodes_total')}，"
                  f"进入候选：{summary['coverage'].get('nodes_in_candidates')}",
                  f"- 缺口：{'；'.join(summary['coverage'].get('gaps') or []) or '无'}"]
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> int:
    db.init_db(config.db_path())
    cases = _load_cases([Path(p) for p in args.cases]) if args.cases else _load_cases(DEFAULT_CASES)
    if not cases:
        print("没有可用的参考案例（cases 文件为空）")
        return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.max_chars:
        os.environ["OCR_AGENT_ANALYSIS_MAX_CHARS"] = str(int(args.max_chars))
    if args.doc:
        wanted = args.doc
        cases = [case for case in cases
                 if case.get("fixture") == wanted or case.get("doc_sha16") == wanted]
        print(f"仅评测：{wanted}（{len(cases)} 条案例）")
    results: list[CaseResult] = []
    modes: dict[str, str] = {}
    coverage = {}
    document_details: list[dict] = []
    calls = tokens = 0
    analyzer = ""
    with db.session(config.db_path()) as conn:
        if args.ensure_fixtures:
            _ensure_fixtures(conn, {case["fixture"] for case in cases
                                    if case.get("fixture")})
        # 同一文档只分析一次（案例共享结果），避免重复调用模型
        cache: dict[str, object] = {}
        for case in cases:
            doc_id = _resolve_document(conn, case)
            if doc_id is None:
                results.append(CaseResult(case["id"], str(case.get("expect")), 
                                          case.get("value") or case.get("match") or "",
                                          False, "样本未导入/未解析"))
                continue
            run_id = _latest_run(conn, doc_id)
            if run_id is None:
                results.append(CaseResult(case["id"], str(case.get("expect")),
                                          case.get("value") or case.get("match") or "",
                                          False, "该文档没有可用解析结果"))
                continue
            key = f"{doc_id}:{run_id}"
            if key not in cache:
                cached = None if args.no_cache else _load_cached(doc_id, run_id, args.mode)
                if cached is not None:
                    cache[key] = cached
                    print(f"[缓存] 复用已保存的分析结果（{doc_id}，{cached.mode}）")
                    result = cached
                    modes[doc_id] = result.mode
                    document_details.append({
                        "document_id": doc_id, "mode": result.mode,
                        "items": len(result.items), "errors": [],
                        "warnings": ["复用缓存结果"], "coverage": result.coverage.model_dump(),
                        "usage": result.usage.model_dump()})
                    results.append(_evaluate_case(case, result))
                    continue
                if args.mode == "llm":
                    if not args.allow_cloud:
                        print("使用 --mode llm 必须显式加 --allow-cloud（本次外发许可）")
                        return 2
                    info = describe_analysis_llm_call(
                        document_name=case.get("fixture") or case["doc_sha16"],
                        parse_run_id=run_id, document_id=doc_id)
                    if args.max_calls:
                        info["max_calls"] = int(args.max_calls)
                    print(f"[外发] {analysis_llm_provider()} / {analysis_llm_model()}"
                          f"；候选上限 {info['max_chars']} 字，调用上限 "
                          f"{info['max_calls']} 次（{doc_id}）")
                    consent = build_analysis_consent(info)
                    ir = load_ir(run_id)
                    cache[key] = analyze_from_ir(
                        doc_id, run_id, ir,
                        options=AnalyzeOptions(mode="llm", consent=consent,
                                               max_calls=info["max_calls"]))
                else:
                    ir = load_ir(run_id)
                    cache[key] = analyze_from_ir(
                        doc_id, run_id, ir,
                        options=AnalyzeOptions(mode="rule"))
                _save_cached(cache[key], args.mode)
                result = cache[key]
                modes[doc_id] = result.mode
                document_details.append({
                    "document_id": doc_id,
                    "mode": result.mode,
                    "items": len(result.items),
                    "errors": result.errors[:5],
                    "warnings": result.warnings[:5],
                    "coverage": result.coverage.model_dump(),
                    "usage": result.usage.model_dump(),
                })
                coverage = result.coverage.model_dump()
                calls += result.usage.calls
                tokens += result.usage.total_tokens
                analyzer = result.analyzer
            result = cache[key]
            results.append(_evaluate_case(case, result))

    total = len(results)
    correct = sum(1 for r in results if r.correct)
    value_cases = [r for r in results if r.expect == "value"]
    recall_hit = sum(1 for r in value_cases if r.correct)
    false_certain = sum(1 for r in results
                        if not r.correct and (r.detail.startswith("错误结论")
                                              or "实际" in r.detail
                                              and "supported" in r.detail))
    summary = {
        "mode": args.mode,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": analysis_llm_model() if args.mode == "llm" else "",
        "provider": analysis_llm_provider() if args.mode == "llm" else "",
        "calls": calls, "tokens": tokens, "analyzer": analyzer,
        "total": total, "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "expect_value": len(value_cases), "recall_hit": recall_hit,
        "recall": recall_hit / len(value_cases) if value_cases else 0.0,
        "false_certain": false_certain,
        "coverage": coverage,
        "cases": [r.__dict__ for r in results],
        "document_modes": modes,
        "documents": document_details,
    }
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = OUT_DIR / f"eval_{args.mode}_{stamp}.json"
    md_path = OUT_DIR / f"eval_{args.mode}_{stamp}.md"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                         encoding="utf-8")
    md_path.write_text(_render_report(summary), encoding="utf-8")
    print(f"正确 {correct}/{total}（{summary['accuracy']:.1%}）"
          f"，召回 {recall_hit}/{len(value_cases)}，"
          f"错误确定结论 {false_certain}，调用 {calls} 次 / {tokens} tokens")
    print(f"→ {md_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["rule", "llm"], default="rule")
    parser.add_argument("--cases", nargs="*", default=None)
    parser.add_argument("--allow-cloud", action="store_true",
                        help="本次运行允许真实调用模型（缺省不调用）")
    parser.add_argument("--max-calls", type=int, default=None)
    parser.add_argument("--no-cache", action="store_true",
                        help="忽略已缓存的分析结果，重新分析")
    parser.add_argument("--doc", default=None,
                        help="只评测指定文档（fixture 名或 SHA-16）")
    parser.add_argument("--max-chars", type=int, default=None,
                        help="单次候选字符上限（临时压低以控制时延/费用）")
    parser.add_argument("--ensure-fixtures", action="store_true",
                        help="自动导入并解析缺失的合成样本")
    return run(parser.parse_args())


if __name__ == "__main__":
    sys.exit(main())
