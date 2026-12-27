"""SQLite FTS5 中文全文检索（阶段 2 · T3）。

中文检索方案（先验证后实施）：
- 索引时在每个 CJK 字符前后插入空格 → unicode61 将每个 CJK 字符视为独立
  token，配合短语匹配实现连续中文检索；
- 查询时用同一分词规则，多词组 AND 连接；
- 支持 1–2 字短词（短语查询）、条款编号（"第六条"/"6.1"）、英文单词；
- 不同文档/ParseRun 通过 UNINDEXED 列严格隔离；
- 不引入外部分词器或向量数据库。

FTS5 MATCH 特殊字符（" * ^ ( ) :）在构建查询前统一移除，防止语法注入。
"""

from __future__ import annotations

import re
import sqlite3
import unicodedata
from pathlib import Path
from typing import Any

# CJK 统一表意文字 + 扩展 A + 兼容表意文字
_CJK_CHAR = re.compile(r"([\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff])")
# FTS5 MATCH 特殊字符
_FTS_SPECIAL = re.compile(r'["*^():;]')


# ---------------------------------------------------------------------------
# 分词与查询构建（纯函数，索引与查询共用同一规则）


def segment_for_fts(text: str) -> str:
    """NFKC 归一化 + 在每个 CJK 字符前后插入空格 → unicode61 独立 token。"""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    result = _CJK_CHAR.sub(r" \1 ", text)
    return " ".join(result.split())


def sanitize_fts_query(query: str) -> str:
    """移除 FTS5 MATCH 特殊字符，防止语法注入。"""
    return _FTS_SPECIAL.sub("", query)


def build_fts_query(query: str) -> str:
    """用户查询 → FTS5 MATCH 表达式。

    每个空白分隔的词组进行 CJK 分词后用短语匹配（双引号括起），
    多个词组之间用 AND 连接。空查询返回空字符串。
    """
    query = sanitize_fts_query(query.strip())
    if not query:
        return ""
    terms = query.split()
    phrases = []
    for term in terms:
        segmented = segment_for_fts(term)
        if segmented:
            phrases.append(f'"{segmented}"')
    return " AND ".join(phrases) if phrases else ""


# ---------------------------------------------------------------------------
# FTS5 表操作


def init_fts_tables(conn: sqlite3.Connection) -> None:
    """创建 FTS5 虚拟表（幂等）。"""
    conn.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS content_fts USING fts5("
        "text, "
        "node_id UNINDEXED, "
        "document_id UNINDEXED, "
        "parse_run_id UNINDEXED, "
        "page_number UNINDEXED, "
        "quote UNINDEXED)"
    )


def index_parse_run(conn: sqlite3.Connection, document_id: str,
                    parse_run_id: str, ir_dict: dict) -> int:
    """将 IR 的全部文本节点索引到 FTS5。返回索引条目数。"""
    sources_by_id = {s["id"]: s for s in ir_dict.get("sources", [])}
    count = 0
    for node in ir_dict.get("nodes", []):
        source_ids = node.get("source_ids", [])
        if not source_ids:
            continue
        source = sources_by_id.get(source_ids[0])
        if source is None:
            continue
        page = source.get("page", 0)
        quote = source.get("quote", node.get("text", ""))
        segmented = segment_for_fts(node.get("text", ""))
        if not segmented:
            continue
        conn.execute(
            "INSERT INTO content_fts(text, node_id, document_id, "
            "parse_run_id, page_number, quote) VALUES(?,?,?,?,?,?)",
            (segmented, node["id"], document_id, parse_run_id, page, quote),
        )
        count += 1
    return count


def delete_document_index(conn: sqlite3.Connection, document_id: str) -> None:
    """删除文档的全部索引条目（文档删除时调用）。"""
    conn.execute("DELETE FROM content_fts WHERE document_id = ?", (document_id,))


def delete_parse_run_index(conn: sqlite3.Connection, parse_run_id: str) -> None:
    """删除指定解析运行的索引条目（ParseRun 重解析时调用）。"""
    conn.execute("DELETE FROM content_fts WHERE parse_run_id = ?", (parse_run_id,))


def get_latest_parse_run_id(conn: sqlite3.Connection, document_id: str) -> str | None:
    """获取文档的最新已 IR 产出 ParseRun ID（优先 completed/partial）。"""
    row = conn.execute(
        "SELECT id FROM parse_runs WHERE document_id = ? "
        "AND ir_artifact IS NOT NULL "
        "ORDER BY created_at DESC LIMIT 1",
        (document_id,),
    ).fetchone()
    return row["id"] if row else None


def search_clauses(conn: sqlite3.Connection, document_id: str, query: str,
                   parse_run_id: str | None = None, *,
                   limit: int = 50) -> list[dict[str, Any]]:
    """全文检索。返回 [{"node_id","page_number","quote","document_id","parse_run_id"}]。

    - ``parse_run_id`` 为 None 时使用文档最新的有 IR 产出的 ParseRun；
    - 查询经 FTS5 MATCH + UNINDEXED 列过滤，严格隔离文档与解析运行；
    - 结果按 FTS5 rank（BM25）排序。
    """
    if not query or not query.strip():
        return []
    if parse_run_id is None:
        parse_run_id = get_latest_parse_run_id(conn, document_id)
    if not parse_run_id:
        return []
    fts_query = build_fts_query(query)
    if not fts_query:
        return []
    cursor = conn.execute(
        "SELECT node_id, page_number, quote "
        "FROM content_fts "
        "WHERE content_fts MATCH ? AND document_id = ? AND parse_run_id = ? "
        "ORDER BY rank LIMIT ?",
        (fts_query, document_id, parse_run_id, limit),
    )
    return [
        {"node_id": row["node_id"],
         "page_number": row["page_number"],
         "quote": row["quote"],
         "document_id": document_id,
         "parse_run_id": parse_run_id}
        for row in cursor
    ]
