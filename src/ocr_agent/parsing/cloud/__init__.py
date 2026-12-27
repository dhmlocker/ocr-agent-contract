"""云端 OCR 子包（阶段 2 扩展）：授权闸门与 DeepSeek-OCR 客户端。"""

from ocr_agent.parsing.cloud.consent import (
    PROVIDER_DEEPSEEK,
    PROVIDER_MINERU,
    CloudConsentRequest,
    ConsentCallback,
    require_consent,
    validate_task_consent,
)
from ocr_agent.parsing.cloud.deepseek_ocr import (
    DeepSeekOcrClient,
    build_table_from_html,
    clean_cloud_text,
    cloud_blocks,
    load_cloud_blocks_from_run_file,
    parse_cloud_page,
    parse_html_table,
    resolve_deepseek_key,
    table_plain_text,
    table_quality_notes,
    table_readable_text,
)
from ocr_agent.parsing.cloud.mineru_ocr import (
    MineruClient,
    MineruError,
    content_list_to_pages,
    load_mineru_blocks_from_run_file,
    resolve_mineru_token,
    summarize_layout,
)

__all__ = [
    "CloudConsentRequest",
    "ConsentCallback",
    "PROVIDER_DEEPSEEK",
    "PROVIDER_MINERU",
    "DeepSeekOcrClient",
    "MineruClient",
    "MineruError",
    "build_table_from_html",
    "clean_cloud_text",
    "cloud_blocks",
    "content_list_to_pages",
    "load_cloud_blocks_from_run_file",
    "load_mineru_blocks_from_run_file",
    "parse_cloud_page",
    "parse_html_table",
    "require_consent",
    "resolve_deepseek_key",
    "resolve_mineru_token",
    "summarize_layout",
    "table_plain_text",
    "table_quality_notes",
    "table_readable_text",
    "validate_task_consent",
]
