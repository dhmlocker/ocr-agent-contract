"""搜索测试共用辅助（避免循环导入）。"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pymupdf

from conftest import NATIVE_PDF
from ocr_agent import config, db
from ocr_agent.parsing import parse_pdf


def seed_and_parse(data_env) -> str:
    """初始化数据库并解析合成原生 PDF，返回 doc_id。"""
    from ocr_agent import config as cfg

    data = NATIVE_PDF.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    rel = f"documents/{sha}.pdf"
    target = cfg.data_dir() / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        page_count = pdf.page_count
    doc_id = "doc-search001"
    with db.session(cfg.db_path()) as conn:
        db.insert_document(conn, doc_id=doc_id, sha256=sha,
                           original_name=NATIVE_PDF.name, storage_rel_path=rel,
                           page_count=page_count, size_bytes=len(data))
    parse_pdf(doc_id)
    return doc_id
