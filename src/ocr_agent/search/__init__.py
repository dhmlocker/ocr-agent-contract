"""检索子包：SQLite FTS5 中文全文检索（阶段 2 · T3）。

中文检索方案（先验证后实施，见 tests/test_search_fts.py）：
- 索引时在每个 CJK 字符前后插入空格 → unicode61 将每个 CJK 字符视为独立 token；
- 查询时同样分词，用短语匹配（双引号）确保字符连续，多词组 AND 连接；
- 支持中文短词（1–2 字）、条款编号（"第六条"/"6.1"）、英文单词及混合文本；
- 不引入外部分词器或向量数据库。
"""

from ocr_agent.search.fts import (
    build_fts_query,
    delete_document_index,
    delete_parse_run_index,
    get_latest_parse_run_id,
    index_parse_run,
    init_fts_tables,
    search_clauses,
    segment_for_fts,
)

__all__ = [
    "build_fts_query",
    "delete_document_index",
    "delete_parse_run_index",
    "get_latest_parse_run_id",
    "index_parse_run",
    "init_fts_tables",
    "search_clauses",
    "segment_for_fts",
]
