"""任务包3 基线：合同语义抽取现状诊断（纯离线，零网络，不打印合同正文）。

用途：
1. 统计每份已解析合同的 IR 规模（页数/节点数/字符数/无文字页）；
2. 统计现有 12 组固定规则的命中情况（字段、命中页、命中数）；
3. 统计"候选可用性"：常见合同要素词在多少页/多少节点出现（说明规则未覆盖
   并不等于原文没有信息）；
4. 输出 markdown 聚合报告（只含统计数字与 SHA-256 前 16 位，不含正文）。

用法：
    uv run python scripts/t3_baseline.py                 # 生成 outputs/t3_baseline/baseline.md
    uv run python scripts/t3_baseline.py --json          # 同时导出 metrics.json
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path

from ocr_agent import config
from ocr_agent.analysis.extract import _FIELD_PATTERNS, extract_fields
from ocr_agent.parsing.runner import load_ir

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "t3_baseline"

# 候选可用性词表（只用于统计"原文有没有相关信息"，不参与抽取）
CANDIDATE_TERMS = {
    "当事人角色": ["甲方", "乙方", "发包人", "承包人", "买方", "卖方", "委托方",
                   "受托方", "出租方", "承租方", "供方", "需方"],
    "金额": ["合同价款", "合同金额", "总价款", "总金额", "合同总额", "货款",
             "租金", "价款", "金额", "人民币", "￥", "元"],
    "付款": ["付款", "支付", "结算", "预付", "进度款", "尾款", "质保金",
             "保证金", "发票", "税率"],
    "时间": ["工期", "履行期限", "服务期限", "签订日期", "签署日期", "生效",
             "开工", "竣工", "交付"],
    "义务": ["验收", "违约", "赔偿", "解除", "保密", "质量", "保修"],
}


def _load_latest_ir(conn: sqlite3.Connection, document_id: str):
    row = conn.execute(
        "SELECT id FROM parse_runs WHERE document_id=? AND ir_artifact IS NOT NULL "
        "ORDER BY created_at DESC LIMIT 1", (document_id,)).fetchone()
    if row is None:
        return None
    return row["id"], load_ir(row["id"])


def _ir_stats(ir) -> dict:
    sources = {s.id: s for s in ir.sources}
    nodes = []
    for node in ir.nodes:
        source = sources[node.source_ids[0]]
        nodes.append({"id": node.id, "text": node.text, "page": source.page,
                      "type": node.type})
    per_page = Counter(node["page"] for node in nodes)
    chars_per_page = Counter()
    for node in nodes:
        chars_per_page[node["page"]] += len(node["text"])
    empty_pages = [page.index for page in ir.pages
                   if page.status == "ok" and chars_per_page.get(page.index, 0) == 0]
    return {
        "pages": len(ir.pages),
        "page_statuses": dict(Counter(page.status for page in ir.pages)),
        "nodes": len(nodes),
        "node_types": dict(Counter(node["type"] for node in nodes)),
        "chars": sum(chars_per_page.values()),
        "chars_per_page_median": sorted(chars_per_page.values())[len(chars_per_page) // 2]
        if chars_per_page else 0,
        "pages_with_text": len(per_page),
        "pages_without_text": empty_pages,
        "nodes_by_page": dict(sorted(per_page.items())),
        "nodes": len(nodes),  # noqa: F601 - 保留可读性：以最终值为准
        "texts": nodes,
    }


def _rule_coverage(nodes: list[dict]) -> dict:
    """现有固定规则的命中分布（每个字段命中几次、落在哪些页）。"""
    hits = {}
    for pattern in _FIELD_PATTERNS:
        pages = []
        count = 0
        for node in nodes:
            for regex in pattern.patterns:
                match = regex.search(node["text"])
                if match and match.group(pattern.value_group).strip():
                    pages.append(node["page"])
                    count += 1
                    break
        hits[pattern.field_name] = {
            "display": pattern.display_name,
            "hits": count,
            "pages": sorted(set(pages)),
        }
    extracted = extract_fields(nodes)
    return {"hits": hits, "extracted": len(extracted),
            "extracted_fields": [item["field_name"] for item in extracted]}


def _candidate_coverage(nodes: list[dict]) -> dict:
    """要素词分布：有多少页/节点包含某类信息（候选召回上界）。"""
    report = {}
    for group, terms in CANDIDATE_TERMS.items():
        term_hits = Counter()
        pages: set[int] = set()
        node_count = 0
        for node in nodes:
            text = node["text"]
            matched = [term for term in terms if term in text]
            if matched:
                node_count += 1
                pages.add(node["page"])
                for term in matched:
                    term_hits[term] += 1
        report[group] = {
            "terms": dict(term_hits.most_common(8)),
            "pages": len(pages),
            "nodes": node_count,
        }
    return report


def measure_document(conn: sqlite3.Connection, doc: dict) -> dict | None:
    loaded = _load_latest_ir(conn, doc["id"])
    if loaded is None:
        return None
    run_id, ir = loaded
    stats = _ir_stats(ir)
    nodes = stats.pop("texts")
    analysis_rows = conn.execute(
        "SELECT kind, field_name, value, semantic_status FROM findings "
        "WHERE document_id=? AND kind='field'", (doc["id"],)).fetchall()
    evidence_pages = sorted({
        row["page_number"] for row in conn.execute(
            "SELECT page_number FROM evidence_records WHERE document_id=?",
            (doc["id"],)).fetchall()})
    return {
        "document_id": doc["id"],
        "sha16": (doc.get("sha256") or "")[:16],
        "name_hint": doc["original_name"][:40],
        "parse_run_id": run_id,
        "ir": stats,
        "rules": _rule_coverage(nodes),
        "candidates": _candidate_coverage(nodes),
        "existing_findings": {
            "fields": len(analysis_rows),
            "field_names": sorted({row["field_name"] for row in analysis_rows}),
            "evidence_pages": evidence_pages,
        },
    }


def render_markdown(metrics: dict) -> str:
    lines = ["# 任务包3 · 语义抽取基线（修改前）", "",
             f"> 生成时间：{metrics['generated_at']}",
             "> 仅含聚合统计与 SHA-256 前 16 位，不含任何合同正文。", ""]
    for doc in metrics["documents"]:
        ir = doc["ir"]
        rules = doc["rules"]
        lines += [f"## {doc['name_hint']}（`{doc['sha16']}`）", "",
                  f"- ParseRun：`{doc['parse_run_id']}`",
                  f"- IR：{ir['pages']} 页 / {ir['nodes']} 节点 / {ir['chars']} 字"
                  f"（中位每页 {ir['chars_per_page_median']} 字，"
                  f"{ir['pages_with_text']} 页有文字，无文字页 {ir['pages_without_text']}）",
                  f"- 节点类型：{ir['node_types']}",
                  f"- 现有规则：命中 {rules['extracted']} 个字段 "
                  f"{rules['extracted_fields']}", ""]
        for name, info in rules["hits"].items():
            if info["hits"]:
                lines.append(f"  - `{name}`（{info['display']}）：{info['hits']} 次，"
                             f"页 {info['pages'][:8]}")
        lines.append("")
        lines.append("候选可用性（原文是否含该类信息，上界估计）：")
        for group, info in doc["candidates"].items():
            lines.append(f"  - {group}：{info['pages']} 页 / {info['nodes']} 节点；"
                         f"常见词 {info['terms']}")
        lines += ["", f"- 历史分析结果：{doc['existing_findings']['fields']} 条字段 "
                      f"{doc['existing_findings']['field_names']}，"
                      f"证据页 {doc['existing_findings']['evidence_pages']}", ""]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(config.db_path())) as conn:
        conn.row_factory = sqlite3.Row
        docs = conn.execute(
            "SELECT id, sha256, original_name FROM documents ORDER BY imported_at"
        ).fetchall()
        documents = []
        for doc in docs:
            measured = measure_document(conn, dict(doc))
            if measured is not None:
                documents.append(measured)
    metrics = {"generated_at": datetime.now().isoformat(timespec="seconds"),
               "data_dir": str(config.data_dir()), "documents": documents}
    (OUT_DIR / "baseline.md").write_text(render_markdown(metrics), encoding="utf-8")
    if args.json:
        (OUT_DIR / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {OUT_DIR / 'baseline.md'}（{len(documents)} 份已解析文档）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
