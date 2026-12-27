"""PDF 原文面板（任务包5 统一工作台布局）。

任务包5 起布局改为统一工作台：中央始终可见 PDF 阅读区；识别文本视图
（原"对照页"右侧栏）由主窗口托管到右侧工作区的「识别文本」页签——本类
仍负责识别内容的渲染与同步逻辑（``ocr_view`` 不再占据自身布局，由外部
父容器展示），页码变化时照常驱动其内容更新。

- 页码由 PdfPreview 的控件驱动，``ocr_view`` 同步展示该页识别内容；
- 识别内容保留标题/段落/表格结构（结构化块优先，缺失时回退整页文本）；
- 坐标不可靠时保持页级定位，不伪造精确高亮。
"""

from __future__ import annotations

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtWidgets import (
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ocr_agent.gui.pdf_preview import PdfPreview
from ocr_agent.gui.rendering import (
    build_page_html,
    doc_summary_html,
    quality_line_html,
)
from ocr_agent.gui.table_geometry import recover_cell_bboxes

PLACEHOLDER = "该文档暂无解析结果（未解析）；点击「开始解析」后，此处按页展示识别内容，点击文本中的定位链接可在左侧 PDF 原文中定位"


class CompareView(QWidget):
    """中央 PDF 原文面板 + 可外挂的识别文本视图（页码/定位逻辑保持同步）。"""

    # 定位结果的用户可见说明（块级高亮 / 仅页级定位），由主窗口显示在状态栏
    locationMessage = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._result: dict | None = None
        self._html_current: str = ""
        self._pdf_path: str | None = None

        self.preview = PdfPreview()
        self.ocr_view = QTextBrowser()
        self.ocr_view.setOpenExternalLinks(False)
        self.ocr_view.setOpenLinks(False)
        self.ocr_view.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.ocr_view.setPlaceholderText(PLACEHOLDER)
        self.ocr_view.anchorClicked.connect(self.handle_anchor)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.preview, 1)

        # 页码变化 → 识别文本视图同步（PdfPreview 自身渲染由其内部信号驱动）
        self.preview.page_spin.valueChanged.connect(self._on_page_changed)

    # ---- 对外接口 ----

    def open_document(self, path, display_name: str | None = None) -> None:
        """打开新的 PDF：中央渲染，识别文本视图清空等待解析结果。"""
        self._result = None
        self._pdf_path = str(path)
        self.preview.open_path(path, display_name=display_name)
        self._update_right(force=True)

    def set_result(self, result: dict | None) -> None:
        """绑定解析任务结果（含逐页 blocks/text），刷新识别文本当前页。"""
        if result == self._result:
            return
        self._result = result if isinstance(result, dict) else None
        self._attach_cell_geometry()
        self._update_right(force=True)

    def _attach_cell_geometry(self) -> None:
        """为表格块补上单元格矩形（优先用 IR 自带 bbox，否则从页面网格线恢复）。

        解析产物本身不改写；结果只挂在内存中的 block 上，供点击定位使用。
        """
        for page_key, info in ((self._result or {}).get("pages") or {}).items():
            if not isinstance(info, dict):
                continue
            for block in info.get("blocks") or []:
                if block.get("type") != "table" or not isinstance(block.get("table"), dict):
                    continue
                table = block["table"]
                bbox = block.get("bbox")
                cell_bboxes: dict[str, list[float]] = {}
                for cell in table.get("cells") or []:
                    cell_bbox = cell.get("bbox")
                    if PdfPreview._bbox_is_trustworthy(cell_bbox):
                        cell_bboxes[f"{cell.get('row')}:{cell.get('col')}"] = list(cell_bbox)
                if (not cell_bboxes and self._pdf_path
                        and PdfPreview._bbox_is_trustworthy(bbox)):
                    try:
                        page_index = int(page_key)
                    except (TypeError, ValueError):
                        continue
                    cell_bboxes = recover_cell_bboxes(
                        self._pdf_path, page_index, bbox, table)
                block["cell_bboxes"] = cell_bboxes

    def current_result(self) -> dict | None:
        """当前绑定的解析结果（供分析页判断"有文字/无文字"等状态）。"""
        return self._result

    def parse_run_id(self) -> str | None:
        """当前绑定结果所属的解析运行 ID（用于任务/文档一致性校验）。"""
        result = self._result
        return str(result.get("parse_run_id")) if result else None

    def go_to_page(self, page_1based: int) -> None:
        """跳转页码（中央 PDF 与识别文本视图同步）。"""
        spin = self.preview.page_spin
        spin.setValue(max(spin.minimum(), min(spin.maximum(), int(page_1based))))

    def current_page(self) -> int:
        return self.preview.current_page()

    # ---- 内部实现 ----

    def _on_page_changed(self, *_args) -> None:
        self._update_right()

    def _page_payload(self, page_index: int) -> dict:
        """返回该页展示数据（结构化块、整页文本回退、状态、质量提示）。"""
        pages = (self._result or {}).get("pages") or {}
        info = pages.get(str(page_index))
        if not isinstance(info, dict):
            return {"blocks": [], "text": "", "status": "未解析",
                    "notes": [], "origin": None}
        return {
            "blocks": info.get("blocks") or [],
            "text": info.get("text") or "",
            "status": str(info.get("status") or "-"),
            "notes": info.get("notes") or [],
            "origin": info.get("text_origin"),
        }

    def _update_right(self, force: bool = False) -> None:
        page_index = self.preview.current_page() - 1
        payload = self._page_payload(page_index)
        nav_pages = self._nav_pages()
        summary = (doc_summary_html(self._result or {})
                   + quality_line_html(self._result or {}))
        html = build_page_html(
            page_index, payload["status"], payload["blocks"], payload["text"],
            nav_pages, doc_summary=summary, page_notes=payload["notes"],
            text_origin=payload["origin"], allow_locate=True)
        if not force and html == self._html_current:
            return
        self._html_current = html
        bar = self.ocr_view.verticalScrollBar()
        position = bar.value()
        self.ocr_view.setHtml(html)
        bar.setValue(min(position, self.ocr_view.verticalScrollBar().maximum()))

    def _nav_pages(self) -> list[int]:
        """有识别内容的页（0 起），供"从识别结果定位原文页"导航。"""
        pages = (self._result or {}).get("pages") or {}
        result = []
        for key, info in pages.items():
            if not isinstance(info, dict):
                continue
            try:
                index = int(key)
            except (TypeError, ValueError):
                continue
            if (info.get("blocks") or (info.get("text") or "").strip()):
                result.append(index)
        return sorted(result)

    def handle_anchor(self, url: QUrl) -> None:
        """内部链接：页码导航；块级「在原文中定位」（仅对已核实坐标生效）。"""
        text = url.toString()
        if text.startswith("compare-page:"):
            try:
                self.go_to_page(int(text.split(":", 1)[1]))
            except ValueError:
                pass
            return
        if text.startswith("locate-cell:"):
            self.locate_cell(text)
            return
        if text.startswith("locate:"):
            self.locate_block(text)

    def _page_only(self, page_index: int, message: str) -> bool:
        """页级降级：跳到正确页、清除旧高亮，并明确说明无法精确高亮。"""
        self.preview.set_highlight(page_index, None)
        self.locationMessage.emit(message)
        return False

    def _find_table_block(self, table_id: str, node_id: str
                          ) -> tuple[dict | None, int]:
        """在当前解析结果中按 table_id / node_id 找表格，返回 (block, 0起页)。"""
        for key, info in ((self._result or {}).get("pages") or {}).items():
            if not isinstance(info, dict):
                continue
            try:
                page_index = int(key)
            except (TypeError, ValueError):
                continue
            for block in info.get("blocks") or []:
                if block.get("type") != "table":
                    continue
                found = ((table_id and str((block.get("table") or {}).get("id") or "")
                          == table_id)
                         or (node_id and str(block.get("node_id") or "") == node_id))
                if found:
                    return block, page_index
        return None, 0

    def locate_cell(self, anchor: str) -> bool:
        """单元格定位：``locate-cell:页:table_id:node_id:行:列``。

        只高亮恢复/保存的可信单元格矩形；没有可信矩形时明确反馈无法精确定位，
        绝不用整表高亮冒充成功。兼容旧格式 ``locate-cell:页:node_id:行:列``。
        """
        parts = anchor.split(":")
        try:
            if len(parts) >= 6:
                page_1based = int(parts[1])
                table_id, node_id = parts[2], parts[3]
                row, col = int(parts[4]), int(parts[5])
            elif len(parts) == 5:
                page_1based = int(parts[1])
                table_id, node_id = "", parts[2]
                row, col = int(parts[3]), int(parts[4])
            else:
                return False
        except ValueError:
            return False
        page_index = page_1based - 1
        block, block_page = self._find_table_block(table_id, node_id)
        if block is None:
            return self._page_only(
                page_index,
                f"已定位到第 {page_1based} 页：未找到该表格，无法精确定位单元格")
        bbox = (block.get("cell_bboxes") or {}).get(f"{row}:{col}")
        if not PdfPreview._bbox_is_trustworthy(bbox):
            return self._page_only(
                block_page,
                f"已定位到第 {block_page + 1} 页：该单元格无可核实坐标，"
                "仅页级定位（未伪造高亮）")
        self.preview.set_highlight(block_page, bbox)
        self.locationMessage.emit(
            f"已高亮第 {block_page + 1} 页表格单元格"
            f"（第 {row + 1} 行第 {col + 1} 列）")
        return True

    def locate_block(self, anchor: str) -> bool:
        """按 node_id 在原文中定位：有已核实坐标则高亮，否则仅跳页。"""
        parts = anchor.split(":")
        if len(parts) < 3:
            return False
        try:
            page_1based = int(parts[1])
        except ValueError:
            return False
        node_id = parts[2]
        page_index = page_1based - 1
        bbox = None
        for key, info in ((self._result or {}).get("pages") or {}).items():
            if not isinstance(info, dict):
                continue
            for block in info.get("blocks") or []:
                if block.get("node_id") == node_id:
                    bbox = block.get("bbox")
                    try:
                        page_index = int(key)
                    except (TypeError, ValueError):
                        pass
                    break
            if bbox:
                break
        if bbox and PdfPreview._bbox_is_trustworthy(bbox):
            self.preview.set_highlight(page_index, bbox)
            self.locationMessage.emit(
                f"已定位到第 {page_index + 1} 页并高亮原文区域")
            return True
        # 无可信坐标：只跳页并清除旧高亮，避免留下上一处框选被误认成本次证据
        self.preview.set_highlight(page_index, None)
        self.locationMessage.emit(
            f"已定位到第 {page_index + 1} 页：无可核实坐标，仅页级定位")
        return False
