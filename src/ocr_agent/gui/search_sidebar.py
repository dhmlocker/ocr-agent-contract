"""检索侧栏：与 PDF 阅读区并排联动（不再独立占据页签）。

- 输入关键词 → 显示匹配文本及上下文（命中词加粗）；
- 点击结果 → 发出 result_activated(hit)，由主窗口跳转 PDF 对应页；
  hit 携带可信 bbox 时高亮原文区域，否则仅页级定位（不伪造位置）。
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ocr_agent.gui.rendering import esc

CONTEXT_CHARS = 70  # 命中词前后保留的上下文字符数


def _bold_matches(text_html: str, terms: list[str]) -> str:
    """对已转义的文本把命中词加粗（大小写不敏感，短语按原文匹配）。"""
    for term in terms:
        if not term:
            continue
        lowered = text_html.lower()
        needle = esc(term).lower()
        if needle not in lowered:
            continue
        out, pos = [], 0
        while True:
            idx = lowered.find(needle, pos)
            if idx < 0:
                out.append(text_html[pos:])
                break
            out.append(text_html[pos:idx])
            out.append(f"<b>{text_html[idx:idx + len(needle)]}</b>")
            pos = idx + len(needle)
        text_html = "".join(out)
    return text_html


def _context_snippet(quote: str, terms: list[str]) -> str:
    """截取首个命中附近的上下文窗口（避免长段落淹没结果列表）。"""
    plain = quote.strip()
    first_idx = -1
    for term in terms:
        if term:
            first_idx = plain.lower().find(term.lower())
            if first_idx >= 0:
                break
    if first_idx < 0:
        return esc(plain[:CONTEXT_CHARS * 2]) + ("…" if len(plain) > CONTEXT_CHARS * 2 else "")
    start = max(0, first_idx - CONTEXT_CHARS)
    end = min(len(plain), first_idx + len(terms[0] or "") + CONTEXT_CHARS)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(plain) else ""
    return prefix + esc(plain[start:end]) + suffix


class SearchSidebar(QWidget):
    """PDF 阅读页右侧的检索侧栏。"""

    search_requested = Signal(str)   # 用户提交检索（按钮/回车）
    result_activated = Signal(dict)  # 点击结果，携带完整 hit（含页码/bbox/precision）

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.input = QLineEdit()
        self.input.setPlaceholderText("输入关键词（中文/条款编号/英文）…")
        self.search_btn = QPushButton("搜索")
        self.results = QListWidget()
        self.results.setWordWrap(True)
        self.results.setSpacing(2)

        row = QHBoxLayout()
        row.addWidget(self.input, 1)
        row.addWidget(self.search_btn)
        layout = QVBoxLayout(self)
        layout.addLayout(row)
        layout.addWidget(QLabel("点击结果跳转 PDF 对应页（有可信坐标时高亮原文区域）："))
        layout.addWidget(self.results, 1)

        self.search_btn.clicked.connect(self._emit_search)
        self.input.returnPressed.connect(self._emit_search)
        self.results.itemClicked.connect(self._emit_result)

        self._show_hint()

    def _emit_search(self) -> None:
        self.search_requested.emit(self.input.text().strip())

    def _emit_result(self, item: QListWidgetItem) -> None:
        hit = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(hit, dict):
            self.result_activated.emit(hit)

    def _show_hint(self) -> str:
        return "（检索结果将显示在这里，并与左侧 PDF 联动）"

    def show_results(self, query: str, hits: list[dict]) -> None:
        """展示检索结果：页码 + 命中词加粗的上下文。"""
        self.results.clear()
        terms = [t for t in query.split() if t] or ([query] if query else [])
        for hit in hits:
            page = int(hit.get("page_number", 0))
            quote = str(hit.get("quote", ""))
            title = f"<b>第 {page + 1} 页</b>"
            # 定位能力如实标注：有可信 bbox 才声称高亮，否则仅页级定位
            if hit.get("bbox") and hit.get("precision") in ("exact", "block"):
                title += "（可高亮）"
            snippet = _context_snippet(quote, terms)
            snippet = _bold_matches(snippet, terms)
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, hit)
            self.results.addItem(item)
            label = QLabel(f"{title}<br><small style='color:#444'>{snippet}</small>")
            label.setWordWrap(True)
            label.setTextFormat(Qt.TextFormat.RichText)
            self.results.setItemWidget(item, label)
            item.setSizeHint(label.sizeHint())
        if not hits:
            empty = QListWidgetItem("（无匹配结果）")
            self.results.addItem(empty)
        self.results.updateGeometries()
