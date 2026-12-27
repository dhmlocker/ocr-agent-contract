"""任务包3 验收补充：纯离线统计（不调用任何云端模型）。

产出：
- 覆盖诊断：44 页（或指定）Document IR 的总页数、候选页数、各主题候选数量、
  实际输入预算、在当前默认预算/旧 2000 字预算下"哪些主题会被发送"；
- 分析统计：最近一次分析版本的模式、调用次数、失败/跳过分组、覆盖范围、
  有效证据数、分析版本 ID。

用法：
  uv run python scripts/t3_offline_report.py                 # 44 页 + 12 页各一份
  uv run python scripts/t3_offline_report.py --doc <doc_id>
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

from ocr_agent import config, db
from ocr_agent.analysis.clause_index import DEFAULT_TOPICS, build_index_from_nodes
from ocr_agent.analysis.llm_extract import analysis_budget, analysis_llm_model
from ocr_agent.parsing.runner import load_ir

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "outputs" / "t3_report"

TARGETS = [
    ("doc-8ebefad50f1c", "44 页 施工合同（匿名样本 C-01）"),
    ("doc-d5a7cec57899", "12 页 医疗设备合同（匿名样本 C-10）"),
]


def _nodes(run_id: str) -> list[dict]:
    ir = load_ir(run_id)
    sources = {source.id: source for source in ir.sources}
    return [{"id": node.id, "text": node.text, "type": node.type,
             "page": sources[node.source_ids[0]].page,
             "precision": sources[node.source_ids[0]].precision}
            for node in ir.nodes]


def _latest_run(conn: sqlite3.Connection, doc_id: str) -> str | None:
    row = conn.execute(
        "SELECT id FROM parse_runs WHERE document_id=? AND ir_artifact IS NOT NULL "
        "ORDER BY created_at DESC LIMIT 1", (doc_id,)).fetchone()
    return row["id"] if row else None


def _simulate_plan(groups: list, max_chars: int, max_calls: int) -> tuple[list[str], list[str]]:
    """模拟引擎的发送计划：返回 (会发送的主题, 会被跳过的主题)。"""
    sent, skipped, used = [], [], 0
    for group in groups:
        if not group.nodes:
            continue
        if used + group.chars > max_chars:
            skipped.append(group.topic)
            continue
        if len(sent) >= max_calls:
            skipped.append(group.topic)
            continue
        sent.append(group.topic)
        used += group.chars
    return sent, skipped


def coverage_report(conn: sqlite3.Connection, doc_id: str, title: str) -> list[str]:
    run_id = _latest_run(conn, doc_id)
    if run_id is None:
        return [f"## {title}", "", "- 没有可用解析结果", ""]
    nodes = _nodes(run_id)
    index = build_index_from_nodes(doc_id, run_id, nodes)
    groups, gaps = index.build_groups()
    coverage = index.coverage(groups)
    budget = analysis_budget()
    sent_now, skipped_now = _simulate_plan(groups, budget["max_chars"], budget["max_calls"])
    sent_old, skipped_old = _simulate_plan(groups, 2000, 6)

    lines = [f"## {title}", "",
             f"- 解析运行：`{run_id}`",
             f"- 总页数：{coverage['pages_total']}，有文字页：{coverage['pages_with_text']}，"
             f"候选覆盖页：{len(coverage['pages_with_candidates'])}",
             f"- IR 节点：{coverage['nodes_total']} 个，进入候选：{coverage['nodes_in_candidates']} 个",
             f"- 主题数：{coverage['groups_total']}，候选总字符：{coverage['candidate_chars']}",
             f"- 预算：总字符上限 {budget['max_chars']}，调用上限 "
             f"{budget['max_calls']}，并行度 3（单主题节点超限记为缺口，不静默截断）", "",
             "| 主题 | 候选节点 | 已选节点 | 字符 | 是否截断 | 当前预算下发/不发 | 旧 2000 字预算 |",
             "|---|---|---|---|---|---|---|"]
    for group in groups:
        lines.append(
            f"| {group.title} | {len(group.nodes) + group.dropped_nodes} | {len(group.nodes)} | {group.chars} | "
            f"{'是' if group.truncated else '否'} | "
            f"{'发送' if group.topic in sent_now else '跳过'} | "
            f"{'发送' if group.topic in sent_old else '跳过'} |")
    lines.append("")
    lines.append(f"- 当前预算：发送 {len(sent_now)} 个主题（{', '.join(sent_now) or '无'}），"
                 f"跳过 {len(skipped_now)} 个")
    lines.append(f"- 旧 2000 字预算：发送 {len(sent_old)} 个主题"
                 f"（{', '.join(sent_old) or '无'}），跳过 {len(skipped_old)} 个")
    if gaps:
        lines.append("- 覆盖缺口：" + "；".join(gaps[:6]))
    lines.append("")
    return lines


def acceptance_stats(conn: sqlite3.Connection, doc_id: str) -> list[str]:
    row = conn.execute(
        "SELECT * FROM analysis_runs WHERE document_id=? ORDER BY created_at DESC LIMIT 1",
        (doc_id,)).fetchone()
    if row is None:
        return ["- 尚无分析版本（未执行过模型分析）", ""]
    usage = json.loads(row["usage_json"] or "{}")
    coverage = json.loads(row["coverage_json"] or "{}")
    warnings = json.loads(row["warnings_json"] or "[]")
    error = row["error"] or ""
    failures = [part for part in error.split("；") if part.strip()]
    findings = conn.execute("SELECT COUNT(*) c FROM findings WHERE analysis_run_id=?",
                            (row["id"],)).fetchone()["c"]
    evidence = conn.execute(
        "SELECT COUNT(*) c FROM evidence_records WHERE finding_id IN "
        "(SELECT id FROM findings WHERE analysis_run_id=?)", (row["id"],)).fetchone()["c"]
    supported = conn.execute(
        "SELECT COUNT(*) c FROM findings WHERE analysis_run_id=? AND semantic_status='supported'",
        (row["id"],)).fetchone()["c"]
    lines = [
        f"- 分析版本：`{row['id']}`（{row['created_at'][:19]}）",
        f"- 关联：document `{doc_id}` / parse_run `{row['parse_run_id']}`",
        f"- 模式：{row['mode']}；分析器：{row['analyzer'] or '-'}",
        f"- 模型调用：{usage.get('calls')} 次（上限 {usage.get('max_calls')}）；"
        f"tokens：{usage.get('total_tokens')}；发送字符：{usage.get('sent_chars')}",
        f"- 主题：已分析 {coverage.get('groups_analyzed')}/{coverage.get('groups_total')}，"
        f"跳过 {len(coverage.get('groups_skipped') or [])} 个"
        f"{('（' + ','.join(coverage.get('groups_skipped')) + '）') if coverage.get('groups_skipped') else ''}",
        f"- 覆盖：候选页 {len(coverage.get('pages_with_candidates') or [])}"
        f"/{coverage.get('pages_total')}，节点 {coverage.get('nodes_in_candidates')}"
        f"/{coverage.get('nodes_total')}",
        f"- 结果：{findings} 条结论，其中原文支持 {supported} 条；有效证据 {evidence} 条",
    ]
    if failures:
        lines.append(f"- 失败分组：{len(failures)} 个 → " + "；".join(failures[:3])[:300])
    if warnings:
        lines.append(f"- 告警 {len(warnings)} 条 → " + "；".join(warnings[:2])[:200])
    lines.append("")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--doc", default=None, help="只统计指定 document_id")
    args = parser.parse_args()

    db.init_db(config.db_path())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = [f"# 任务包3 离线统计（模型 {analysis_llm_model()}）", "",
             f"> 生成时间：{datetime.now().isoformat(timespec='seconds')}",
             "> 纯离线：只读 IR / 数据库，不调用任何模型；不含合同正文。", "",
             "## 一、覆盖诊断", ""]
    with db.session(config.db_path()) as conn:
        targets = [(args.doc, args.doc)] if args.doc else TARGETS
        for doc_id, title in targets:
            lines.extend(coverage_report(conn, doc_id, title))
        lines += ["## 二、分析统计（最近一次分析版本）", ""]
        for doc_id, title in targets:
            lines.append(f"### {title}")
            lines.extend(acceptance_stats(conn, doc_id))

    path = OUT_DIR / "offline_check.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:60]))
    print(f"\n→ {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
