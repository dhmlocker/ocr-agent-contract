"""阶段 2 · T3 测试：SQLite FTS5 中文全文检索。

覆盖验收要求：中文关键词/短词/条款编号/跨段落/文档隔离/ParseRun 隔离/
重新解析索引更新/页码引用正确/空关键词与特殊字符处理。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import NATIVE_PDF, data_env  # noqa: F401 - data_env 为 pytest 夹具
from ocr_agent import config, db
from ocr_agent.parsing import parse_pdf
from ocr_agent.search.fts import (
    build_fts_query,
    get_latest_parse_run_id,
    index_parse_run,
    init_fts_tables,
    search_clauses,
    segment_for_fts,
)


@pytest.fixture()
def parsed_doc(data_env):
    """解析合成原生 PDF 并索引，返回 (doc_id, run_id)。"""
    import hashlib

    import pymupdf

    data = NATIVE_PDF.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    rel = f"documents/{sha}.pdf"
    target = config.data_dir() / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        page_count = pdf.page_count
    doc_id = "doc-search001"
    with db.session(config.db_path()) as conn:
        db.insert_document(conn, doc_id=doc_id, sha256=sha,
                           original_name=NATIVE_PDF.name, storage_rel_path=rel,
                           page_count=page_count, size_bytes=len(data))
    run = parse_pdf(doc_id)
    assert run.status == "completed"
    return doc_id, run.id


# ---------------------------------------------------------------------------
# 分词与查询构建单元测试


def test_segment_cjk():
    assert segment_for_fts("甲方") == "甲 方"
    assert segment_for_fts("6.1 预付款") == "6.1 预 付 款"
    assert segment_for_fts("quality") == "quality"
    assert segment_for_fts("") == ""


def test_build_fts_query_basic():
    assert build_fts_query("甲方") == '"甲 方"'
    assert build_fts_query("违约") == '"违 约"'
    assert build_fts_query("第六条") == '"第 六 条"'


def test_build_fts_query_multi_term():
    result = build_fts_query("甲方 付款")
    assert result == '"甲 方" AND "付 款"'


def test_build_fts_query_empty():
    assert build_fts_query("") == ""
    assert build_fts_query("   ") == ""


def test_build_fts_query_special_chars():
    # FTS5 特殊字符（引号/星号/插入符等）被移除，AND 在短语内不构成操作符
    result = build_fts_query('甲方"AND*')
    assert "*" not in result
    assert "^" not in result
    # AND 出现在短语引号内是安全的（FTS5 不解析短语内关键字）
    assert result.startswith('"') and result.endswith('"')


# ---------------------------------------------------------------------------
# 端到端搜索测试


def test_chinese_keyword_search(parsed_doc):
    doc_id, run_id = parsed_doc
    with db.session(config.db_path()) as conn:
        results = search_clauses(conn, doc_id, "验收合格")
    assert len(results) > 0, "应匹配到'验收合格'"
    assert any("验收合格" in r["quote"] for r in results), \
        "引用文本应包含关键词"


def test_short_word_search(parsed_doc):
    """一至两个汉字的短词检索。"""
    doc_id, run_id = parsed_doc
    with db.session(config.db_path()) as conn:
        # 两字短词
        results_2char = search_clauses(conn, doc_id, "甲方")
        assert len(results_2char) > 0, "两字短词'甲方'应有结果"
        assert all("甲" in r["quote"] or "方" in r["quote"]
                   for r in results_2char)
        # 单字检索
        results_1char = search_clauses(conn, doc_id, "甲")
        assert len(results_1char) > 0, "单字'甲'应有结果"


def test_clause_number_search(parsed_doc):
    """合同条款编号检索。"""
    doc_id, run_id = parsed_doc
    with db.session(config.db_path()) as conn:
        results = search_clauses(conn, doc_id, "第六条")
        assert len(results) > 0, "条款编号'第六条'应有结果"
        assert any("第六条" in r["quote"] for r in results)

        results_2 = search_clauses(conn, doc_id, "6.1")
        assert len(results_2) > 0, "编号'6.1'应有结果"
        assert any("6.1" in r["quote"] for r in results_2)


def test_cross_paragraph_search(parsed_doc):
    """跨段落关键词检索：同一关键词出现在多个段落。"""
    doc_id, run_id = parsed_doc
    with db.session(config.db_path()) as conn:
        results = search_clauses(conn, doc_id, "甲方")
        pages = {r["page_number"] for r in results}
        assert len(pages) >= 1, "应至少命中一个页面"
        assert len(results) >= 2, "应命中多个段落"


def test_document_isolation(data_env):
    """不同文档之间严格隔离。"""
    import hashlib

    import pymupdf

    # 文档 1
    data1 = NATIVE_PDF.read_bytes()
    sha1 = hashlib.sha256(data1).hexdigest()
    rel1 = f"documents/{sha1}.pdf"
    (config.data_dir() / rel1).parent.mkdir(parents=True, exist_ok=True)
    (config.data_dir() / rel1).write_bytes(data1)
    with pymupdf.open(stream=data1, filetype="pdf") as p:
        pc1 = p.page_count
    doc1 = "doc-iso-test1"
    with db.session(config.db_path()) as conn:
        db.insert_document(conn, doc_id=doc1, sha256=sha1,
                           original_name="iso1.pdf", storage_rel_path=rel1,
                           page_count=pc1, size_bytes=len(data1))
    run1 = parse_pdf(doc1)

    # 文档 2：同一 PDF 但不同 doc_id（内容相同但隔离）
    data2 = NATIVE_PDF.read_bytes()
    sha2 = hashlib.sha256(data2 + b"isolation").hexdigest()  # 不同 sha
    rel2 = f"documents/{sha2}.pdf"
    (config.data_dir() / rel2).parent.mkdir(parents=True, exist_ok=True)
    (config.data_dir() / rel2).write_bytes(data2)
    doc2 = "doc-iso-test2"
    with db.session(config.db_path()) as conn:
        db.insert_document(conn, doc_id=doc2, sha256=sha2,
                           original_name="iso2.pdf", storage_rel_path=rel2,
                           page_count=pc1, size_bytes=len(data2))
    # 为 doc2 建立独立索引（用文档 2 的 sha 而不是文档 1）
    from ocr_agent.parsing import load_ir
    ir = load_ir(run1.id)
    ir_dict = json.loads(Path(run1.ir_artifact).read_text(encoding="utf-8"))
    ir_dict["document_id"] = doc2
    ir_dict["parse_run_id"] = "pr-iso-run2"
    from ocr_agent.search.fts import index_parse_run

    with db.session(config.db_path()) as conn:
        conn.execute("INSERT INTO parse_runs(id, document_id, engine, engine_version, "
                     "config_hash, requested_pages, status, failed_pages, "
                     "raw_artifact, ir_artifact, created_at) "
                     "VALUES('pr-iso-run2', ?, 'pymupdf-text', 'test', 'hash', "
                     "'[]', 'completed', '[]', '', ?, ?)",
                     (doc2, ir_dict["ir_artifact"] if "ir_artifact" in ir_dict
                      else "", db.now_iso()))
        index_parse_run(conn, doc2, "pr-iso-run2", ir_dict)

    # doc1 搜索有结果
    with db.session(config.db_path()) as conn:
        results1 = search_clauses(conn, doc1, "验收合格", parse_run_id=run1.id)
    assert len(results1) > 0
    assert all(r["document_id"] == doc1 for r in results1)

    # doc2 也有结果（相同内容）
    with db.session(config.db_path()) as conn:
        results2 = search_clauses(conn, doc2, "验收合格",
                                  parse_run_id="pr-iso-run2")
    assert len(results2) > 0
    assert all(r["document_id"] == doc2 for r in results2)

    # 两个文档的结果完全隔离
    assert all(r["document_id"] != doc2 for r in results1)
    assert all(r["document_id"] != doc1 for r in results2)


def test_parse_run_isolation(parsed_doc):
    """同一文档不同 ParseRun 之间隔离。"""
    doc_id, run_id = parsed_doc
    # 手动插入第二个 parse run 的索引（模拟另一次解析）
    ir_dict = {"nodes": [{"id": "n-test-0001", "type": "paragraph",
                          "text": "独有内容：隔离测试标记",
                          "source_ids": ["s-test-0001"]}],
               "sources": [{"id": "s-test-0001", "node_id": "n-test-0001",
                            "page": 0, "quote": "独有内容：隔离测试标记"}]}
    from ocr_agent.search.fts import index_parse_run

    with db.session(config.db_path()) as conn:
        index_parse_run(conn, doc_id, "pr-other-run", ir_dict)

    # 按 run1 搜索 → 不含 run2 的独有内容
    with db.session(config.db_path()) as conn:
        results_r1 = search_clauses(conn, doc_id, "隔离测试标记",
                                    parse_run_id=run_id)
    assert len(results_r1) == 0, "run1 搜索不应返回 run2 的内容"

    # 按 run2 搜索 → 命中独有内容
    with db.session(config.db_path()) as conn:
        results_r2 = search_clauses(conn, doc_id, "隔离测试标记",
                                    parse_run_id="pr-other-run")
    assert len(results_r2) > 0, "run2 搜索应命中独有内容"


def test_reparse_index_update(parsed_doc):
    """重新解析后新 ParseRun 的索引可搜索。"""
    doc_id, run_id = parsed_doc
    # 重新解析
    run2 = parse_pdf(doc_id)
    assert run2.id != run_id, "重解析产生新 ParseRun"
    assert run2.status == "completed"

    # 新 run 的结果可搜索
    with db.session(config.db_path()) as conn:
        results = search_clauses(conn, doc_id, "验收合格")
    assert len(results) > 0
    assert all(r["parse_run_id"] == run2.id for r in results), \
        "默认搜索应使用最新 ParseRun"


def test_search_result_page_and_quote(parsed_doc):
    """搜索结果的页码和来源引用正确。"""
    doc_id, run_id = parsed_doc
    with db.session(config.db_path()) as conn:
        results = search_clauses(conn, doc_id, "第六条")
    assert results, "应命中第六条"
    for r in results:
        assert isinstance(r["page_number"], int)
        assert 0 <= r["page_number"] < 2
        assert r["quote"], "引用不应为空"
        assert r["node_id"].startswith("n-")
        assert r["document_id"] == doc_id
        assert r["parse_run_id"] == run_id


def test_search_empty_and_special(data_env):
    """空关键词、特殊字符、无结果处理。"""
    import hashlib

    import pymupdf

    data = NATIVE_PDF.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    rel = f"documents/{sha}.pdf"
    target = config.data_dir() / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    import pymupdf as _pm

    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        page_count = pdf.page_count
    doc_id = "doc-searchempty"
    with db.session(config.db_path()) as conn:
        db.insert_document(conn, doc_id=doc_id, sha256=sha,
                           original_name="empty_search.pdf", storage_rel_path=rel,
                           page_count=page_count, size_bytes=len(data))
    run = parse_pdf(doc_id)
    assert run.status == "completed"

    with db.session(config.db_path()) as conn:
        # 空关键词
        assert search_clauses(conn, doc_id, "") == []
        assert search_clauses(conn, doc_id, "   ") == []
        # 特殊字符（FTS5 语法字符）不崩溃
        results = search_clauses(conn, doc_id, '"(test)*:^')
        assert isinstance(results, list)
        # 无结果
        results_none = search_clauses(conn, doc_id, "不存在的词汇XYZ")
        assert results_none == []


def test_search_latest_parse_run(parsed_doc):
    """默认搜索使用最新有 IR 产出的 ParseRun。"""
    doc_id, run_id = parsed_doc
    with db.session(config.db_path()) as conn:
        latest = get_latest_parse_run_id(conn, doc_id)
    assert latest == run_id, "最新 ParseRun 应为当前运行的 ID"
