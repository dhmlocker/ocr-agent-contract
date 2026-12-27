"""单窗口工作台：左（文档/任务列表）· 中（PDF 阅读+检索侧栏 / 识别对照）· 右（任务详情）。

界面线程不做耗时工作：所有网络调用与磁盘读取经后台线程
（HealthTaskPoller / ActionRunner），PDF 渲染由 pypdfium2 完成。
所有异常都以可见横幅/状态栏提示，不出现无提示卡住。

- 窗口几何与分隔条位置记忆在 QSettings，恢复时防超出屏幕；
- 中央区三个页签：
  · "PDF 阅读"= PDF 原文 + 检索侧栏联动（点击结果跳页，有可信 bbox 时高亮，
    坐标不可信时仅页级定位，不伪造位置）；
  · "识别对照"= 原始 PDF 页与 OCR 识别结果并排、页码同步、页码导航；
  · "合同分析"= 字段/证据/问答/智能助手/导出；
- 识别结果按页渲染（标题/段落/表格含合并单元格），文本经 HTML 转义、无外部资源；
- 页签切换策略：后台轮询/任务刷新/结果加载绝不切换中央页签；仅用户主动
  操作（选择任务、点击检索结果）才切换页面。解析完成时只给状态栏提示；
- 云端解析（DeepSeek-OCR）在提交前弹出授权确认框；拒绝则不产生任何请求。
"""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from PySide6.QtCore import Qt, QSettings, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QStatusBar,
    QTabWidget,
    QTextBrowser,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ocr_agent import config as _config
from ocr_agent.agent.llm import describe_llm_call
from ocr_agent.analysis.llm_extract import (
    build_analysis_consent,
    describe_analysis_llm_call,
)
from ocr_agent.parsing.cloud import (
    PROVIDER_DEEPSEEK,
    PROVIDER_MINERU,
    CloudConsentRequest,
)

from ocr_agent.parsing.cloud.deepseek_ocr import DeepSeekOcrClient
from ocr_agent.parsing.runner import run_engine_matches

from ocr_agent.gui.api_client import ActionRunner, ApiClient, HealthTaskPoller
from ocr_agent.gui.compare_view import CompareView
from ocr_agent.gui.pdf_preview import PdfPreview
from ocr_agent.gui.process_manager import ProcessManager
from ocr_agent.gui.rendering import (
    CONFIDENCE_TEXT,
    MODE_TEXT,
    SEMANTIC_TEXT,
    analysis_block_html,
    analysis_scope_html,
    esc as _esc,
    field_findings_html,
    summarize_findings,
    table_html as _table_html,
)

REPO_ROOT = Path(__file__).resolve().parents[3]

STATUS_TEXT = {
    "queued": "排队中",
    "running": "运行中",
    "completed": "已完成",
    "partial": "部分完成",
    "needs_human": "需人工处理",
    "failed": "失败",
    "cancelled": "已取消",
}

TASK_TYPE_TEXT = {
    "mock": "模拟",
    "parse": "解析",
    "analyze": "分析",
    "ask": "问答",
    "agent": "Agent",
}

class MainWindow(QMainWindow):
    def __init__(self, manager: ProcessManager, *,
                 settings: QSettings | None = None) -> None:
        super().__init__()
        self.setWindowTitle("合同文档智能处理助手")

        self.manager = manager
        self.client = ApiClient(manager.base_url, manager.token)
        self.runner = ActionRunner(self)
        self.poller = HealthTaskPoller(self.client, interval_s=1.0, parent=self)
        self._settings = settings or QSettings("ocr-agent-contract", "workbench")

        self._closing = False
        self._error_source = ""
        self._pending_select_doc: str | None = None
        self._pending_select_task: str | None = None
        self._documents: list[dict] = []
        self._tasks: list[dict] = []
        self._current_document_id: str | None = None
        self._current_task_id: str | None = None
        self._ui_ticks = 0
        self._last_health: dict = {}
        self._cloud_consent_hook = None  # 自动化测试可注入：替代授权对话框
        self._llm_consent_hook = None    # 自动化测试可注入：替代 Agent 大模型授权对话框
        # 自动化测试可注入：替代"合同分析大模型外发"三选一对话框
        # 返回 "llm"（授权大模型）/ "rule"（仅规则）/ None（取消）
        self._analysis_consent_hook = None
        self._reparse_confirm_hook = None  # 自动化测试可注入：替代"重新解析"确认对话框
        self._export_path_hook = None    # 自动化测试可注入：替代导出保存对话框
        self._analysis_loaded: str | None = None  # doc_id for cached analysis
        self._events_text_cache: str = ""
        self._summary_text_cache: str = ""
        self._qa_html_current: str = ""
        self._parse_done_notified: set[str] = set()  # 已提示过"解析完成"的任务
        self._analysis_state = "idle"
        self._analysis_tasks_seen: set[tuple[str, str]] = set()
        # 最近一次渲染输入（供解析结果绑定后重绘，不重新请求接口）
        self._analysis_findings: list[dict] = []
        self._analysis_run_info: dict | None = None
        self._analysis_has_results = False
        # 最近一次分析任务覆盖的页/文本块（展示"分析范围"，证明整份文档参与）
        self._analysis_scope: dict | None = None
        # 最近一次分析的版本信息（模式/覆盖/用量/告警）：任务结果与 API 负载共用
        self._analysis_run_summary: dict | None = None

        self._build_ui()
        self._connect_signals()

        # UI 存活心跳计数（供自动化测试验证事件循环未被阻塞）
        self._tick_timer = QTimer(self)
        self._tick_timer.setInterval(200)
        self._tick_timer.timeout.connect(self._on_tick)
        self._tick_timer.start()

        self.poller.start()
        self._restore_window_geometry()

    # ------------------------------------------------------------------ UI

    def _build_ui(self) -> None:
        # ============ 顶部工具条：唯一动作入口（导入/解析/分析/取消） ============
        # 任务包5 整改：动作只在此出现一次；右侧三视图是内容视图（自带页签），
        # 左侧导航只负责文档与任务列表。
        self.import_btn = QPushButton("＋ 导入 PDF")
        self.toolbar_doc_label = QLabel("未选择文档")
        self.toolbar_doc_label.setStyleSheet("font-weight:600; color:#283646;")
        self.parse_pill = QLabel("")
        self.parse_pill.setStyleSheet(
            "background:#e9f5e9; border:1px solid #c5e3c6; color:#367144;"
            "padding:2px 8px; border-radius:3px; font-size:11px;")
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.setToolTip("取消当前运行/排队中的任务（真实停止并释放后台）")

        toolbar = QWidget()
        tb = QHBoxLayout(toolbar)
        tb.setContentsMargins(10, 6, 10, 6)
        tb.setSpacing(8)
        tb.addWidget(self.import_btn)
        tb.addWidget(QLabel("当前文档:"))
        tb.addWidget(self.toolbar_doc_label, 0)
        tb.addWidget(self.parse_pill)
        tb.addStretch(1)
        self.model_settings_btn = QPushButton("⚙ 模型设置")
        self.model_settings_btn.setToolTip("配置合同分析模型与 Agent 决策模型（Ollama/云端）")
        tb.addWidget(self.model_settings_btn)
        tb.addWidget(self.cancel_btn)

        # ================= 左侧导航（窄条收起永不消失 + 分节可折叠） =================
        self.doc_list = QListWidget()
        self.task_list = QListWidget()
        self.doc_compact_label = QLabel("未选择文档")
        self.doc_compact_label.setWordWrap(True)

        def _nav_section(title: str) -> tuple[QWidget, QVBoxLayout, QPushButton]:
            """原型同款分节：标题行可折叠，返回 (section, body布局, 折叠按钮)。"""
            section = QWidget()
            v = QVBoxLayout(section)
            v.setContentsMargins(1, 1, 1, 1)
            v.setSpacing(0)
            toggle = QPushButton(title)
            toggle.setCheckable(True)
            toggle.setChecked(True)
            toggle.setStyleSheet(
                "QPushButton{text-align:left; padding:6px 8px; font-weight:600;"
                "background:#eff1f4; border:1px solid #d3d7de; border-radius:3px;}"
                "QPushButton::checked{background:#e8edf3;}")
            body_wrap = QWidget()
            body = QVBoxLayout(body_wrap)
            body.setContentsMargins(8, 7, 8, 7)
            body.setSpacing(6)
            v.addWidget(toggle)
            v.addWidget(body_wrap)
            toggle.toggled.connect(body_wrap.setVisible)
            return section, body, toggle

        doc_section, doc_body, _ = _nav_section("▣ 文档")
        doc_body.addWidget(self.doc_compact_label)
        doc_body.addWidget(self.doc_list, 1)

        task_section, task_body, _ = _nav_section("◷ 任务")
        self.task_list.setMaximumHeight(130)
        task_body.addWidget(self.task_list)


        # 展开态：分节正文
        self.nav_expanded = QWidget()
        left_layout = QVBoxLayout(self.nav_expanded)
        left_layout.setContentsMargins(6, 6, 6, 6)
        left_layout.setSpacing(6)
        left_layout.addWidget(doc_section, 3)
        left_layout.addWidget(task_section, 1)

        # 收起态：48–56px 窄条，展开按钮永久可见（导航永不消失）
        self.nav_collapse_btn = QPushButton("☰")
        self.nav_collapse_btn.setFixedWidth(40)
        self.nav_collapse_btn.setToolTip("展开左侧导航（文档/任务）")
        self.nav_strip = QWidget()
        self.nav_strip.setFixedWidth(52)
        strip_layout = QVBoxLayout(self.nav_strip)
        strip_layout.setContentsMargins(6, 8, 6, 8)
        strip_layout.setSpacing(10)
        strip_layout.addWidget(self.nav_collapse_btn)
        strip_glyph_doc = QLabel("📄")
        strip_glyph_doc.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        strip_glyph_task = QLabel("◷")
        strip_glyph_task.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        strip_layout.addWidget(strip_glyph_doc)
        strip_layout.addStretch(1)
        strip_layout.addWidget(strip_glyph_task)

        self.left_panel = QStackedWidget()
        # QStackedWidget 默认最小尺寸取所有页的最大值，会顶住分隔器无法收窄；
        # 显式放宽为窄条宽度，收起/展开宽度由 _set_nav_expanded 控制
        self.left_panel.setMinimumWidth(52)
        self.left_panel.addWidget(self.nav_expanded)   # index 0 = 展开
        self.left_panel.addWidget(self.nav_strip)      # index 1 = 窄条
        self._nav_expanded_width = 240

        # ---- 中央：错误横幅 + 两个页签（占据主要空间） ----
        self.error_banner = QLabel("")
        self.error_banner.setWordWrap(True)
        self.error_banner.setStyleSheet(
            "background:#5a1f1f; color:#ffd9d9; padding:6px; border-radius:4px;"
        )
        self.error_banner.hide()

        # 解析入口控件（挂在「识别文本」视图顶部，任务包5 整改）
        self.engine_combo = QComboBox()
        self.engine_combo.addItem("本地 OCR（离线）", "local")
        self.engine_combo.addItem("DeepSeek-OCR 云端", "deepseek")
        self.engine_combo.addItem("MinerU 云端（复杂表格）", "mineru")
        self.engine_combo.setMinimumWidth(150)
        self.engine_combo.setToolTip("解析引擎：本地离线 / 云端 OCR（需逐次授权）")
        self.parse_btn = QPushButton("开始解析")
        self.parse_btn.setEnabled(False)

        # ============ 中央 PDF 阅读区（始终可见，工具行由 PdfPreview 提供） ============
        self.compare = CompareView()
        self.preview = self.compare.preview  # 兼容：阅读区 PDF 控件
        self.compare.setMinimumWidth(320)

        # ============ 右侧工作区：合同分析 / 智能问答 / 识别文本 ============

        analysis_view_wrap = QWidget()
        analysis_layout = QVBoxLayout(analysis_view_wrap)
        analysis_layout.setContentsMargins(4, 2, 4, 2)
        # 合同概览视图顶部：开始/重新分析（唯一分析入口）+ 真实运行状态
        self.analyze_btn = QPushButton("开始分析")
        self.analyze_btn.setEnabled(False)
        self.analyze_btn.setToolTip("提取合同字段与证据；技术细节见底部详情")
        # 同一控件的两个名字：视图内叫 analysis_start_btn，历史调用/测试用 analyze_btn
        self.analysis_start_btn = self.analyze_btn
        self.analysis_state_label = QLabel("尚未执行合同分析")
        self.analysis_state_label.setWordWrap(True)
        self.export_json_btn = QPushButton("导出 JSON")
        self.export_md_btn = QPushButton("导出 Markdown")
        analysis_action_row = QHBoxLayout()
        analysis_action_row.addWidget(self.analysis_start_btn)
        analysis_action_row.addWidget(self.analysis_state_label, 1)
        analysis_action_row.addWidget(self.export_json_btn)
        analysis_action_row.addWidget(self.export_md_btn)
        analysis_layout.addLayout(analysis_action_row)
        self.analysis_view = QTextBrowser()
        self.analysis_view.setOpenExternalLinks(False)
        self.analysis_view.setOpenLinks(False)
        # 条目正文略放大：长条款分行后仍保持可读（不改变布局结构）
        _analysis_font = self.analysis_view.font()
        _analysis_font.setPointSizeF(max(_analysis_font.pointSizeF(), 10.5))
        self.analysis_view.setFont(_analysis_font)
        # 右侧内容留出内边距，长条款换行后不贴边（不改整体布局）
        self.analysis_view.document().setDocumentMargin(10)
        self.analysis_view.setPlaceholderText(
            '点击上方「开始分析」后，此处展示合同概览与证据引用')
        analysis_layout.addWidget(self.analysis_view, 1)

        # 「智能问答」视图：提问 → Agent 自主查证 → 带原文证据的回答。
        # 证据「查看原文」直接在中央 PDF 定位（页面不切换，答案保留）；
        # 不绑定会因默认 openLinks=True 内部导航到空文档（内容消失且不跳转）。
        agent_view_wrap = QWidget()
        agent_page_layout = QVBoxLayout(agent_view_wrap)
        agent_page_layout.setContentsMargins(4, 2, 4, 2)
        self.agent_doc_label = QLabel("当前文档：未选择（请先在左侧选择合同）")
        self.agent_doc_label.setWordWrap(True)
        self.agent_doc_label.setStyleSheet("color:#555;")
        agent_hint = QLabel(
            "用自然语言提问，Agent 自动检索条款作答；大模型决策需在弹窗中逐次授权外发。"
            "回答附原文证据，点「查看原文」直接在左侧 PDF 定位，本页答案不会被切走。")
        agent_hint.setWordWrap(True)
        agent_hint.setStyleSheet("color:#777;")
        agent_goal_row = QHBoxLayout()
        self.agent_goal_input = QLineEdit()
        self.agent_goal_input.setPlaceholderText(
            "例如：合同总价款是多少？/ 尾款什么时候支付？有什么条件？")
        self.agent_run_btn = QPushButton("运行 Agent")
        agent_goal_row.addWidget(self.agent_goal_input, 1)
        agent_goal_row.addWidget(self.agent_run_btn)
        self.agent_view = QTextBrowser()
        self.agent_view.setReadOnly(True)
        self.agent_view.setOpenLinks(False)
        self.agent_view.setOpenExternalLinks(False)
        self.agent_view.anchorClicked.connect(self.on_analysis_anchor_clicked)
        self.agent_view.setPlaceholderText(
            "选择合同并输入问题后点「运行 Agent」，结论与证据将显示在这里")
        agent_page_layout.addWidget(self.agent_doc_label)
        agent_page_layout.addWidget(agent_hint)
        agent_page_layout.addLayout(agent_goal_row)
        agent_page_layout.addWidget(self.agent_view, 1)

        # 「识别文本」视图：检索入口 + 按页识别内容（点击行内定位链接 → 中央 PDF）
        self.compare.ocr_view.setMinimumWidth(300)
        ocr_view_wrap = QWidget()
        ocr_layout = QVBoxLayout(ocr_view_wrap)
        ocr_layout.setContentsMargins(4, 2, 4, 2)
        # 识别文本视图顶部：解析引擎 + 开始/重新解析（唯一解析入口，任务包5 整改）
        ocr_action_row = QHBoxLayout()
        ocr_action_row.addWidget(QLabel("解析引擎"))
        ocr_action_row.addWidget(self.engine_combo, 1)
        ocr_action_row.addWidget(self.parse_btn)
        ocr_layout.addLayout(ocr_action_row)
        ocr_layout.addWidget(self.compare.ocr_view, 1)

        self.right_tabs = QTabWidget()
        self.right_tabs.setDocumentMode(True)
        self.right_tabs.addTab(analysis_view_wrap, "合同分析")
        self.right_tabs.addTab(agent_view_wrap, "智能问答")
        self.right_tabs.addTab(ocr_view_wrap, "识别文本")
        self.right_tabs.setMinimumWidth(300)

        # ============ 底部抽屉：解析摘要 / 执行记录 / 高级详情（可拖高、可收起） ============
        self.doc_info_label = QLabel("文档信息：-")
        self.doc_info_label.setWordWrap(True)
        self.task_id_label = QLabel("-")
        self.task_status_label = QLabel("-")
        self.task_reason_label = QLabel("-")
        self.task_reason_label.setWordWrap(True)
        self.events_view = QPlainTextEdit()
        self.events_view.setReadOnly(True)
        self.events_view.setPlaceholderText("任务执行记录（状态变更）")
        self.result_view = QPlainTextEdit()
        self.result_view.setReadOnly(True)
        self.result_view.setPlaceholderText("解析成功/部分/失败、文本覆盖与需关注的页面")
        self.parse_detail_view = QPlainTextEdit()
        self.parse_detail_view.setReadOnly(True)
        self.parse_detail_view.setPlaceholderText("逐页解析明细（页状态/内容块/坐标空间）")
        self.analysis_detail_view = QPlainTextEdit()
        self.analysis_detail_view.setReadOnly(True)
        self.analysis_detail_view.setPlaceholderText(
            "执行合同分析后显示：分析模式/覆盖/用量/未完成范围")
        self.agent_raw_view = QPlainTextEdit()
        self.agent_raw_view.setReadOnly(True)
        self.agent_raw_view.setPlaceholderText("运行智能问答后显示原始多轮记录")

        self.drawer_body = QStackedWidget()
        summary_page = QWidget()
        summary_layout = QVBoxLayout(summary_page)
        summary_layout.setContentsMargins(10, 6, 10, 6)
        summary_layout.addWidget(QLabel("<b>解析摘要</b>"
                                        "<small>（正文阅读在中央 PDF 区）</small>"))
        summary_layout.addWidget(self.result_view, 1)
        self.drawer_body.addWidget(summary_page)
        events_page = QWidget()
        events_layout = QVBoxLayout(events_page)
        events_layout.setContentsMargins(10, 6, 10, 6)
        events_layout.addWidget(QLabel("<b>执行记录</b>"))
        events_layout.addWidget(self.events_view, 1)
        self.drawer_body.addWidget(events_page)
        advanced_page = QWidget()
        advanced_scroll = QScrollArea()
        advanced_scroll.setWidgetResizable(True)
        advanced_scroll.setFrameShape(QFrame.NoFrame)
        advanced_inner = QWidget()
        advanced_layout = QVBoxLayout(advanced_inner)
        advanced_layout.setContentsMargins(10, 6, 10, 6)
        advanced_layout.addWidget(self.doc_info_label)
        detail_form_row1 = QHBoxLayout()
        detail_form_row1.addWidget(QLabel("任务 ID："))
        detail_form_row1.addWidget(self.task_id_label, 1)
        advanced_layout.addLayout(detail_form_row1)
        advanced_layout.addWidget(QLabel("状态："))
        advanced_layout.addWidget(self.task_status_label)
        advanced_layout.addWidget(QLabel("停止/中断原因："))
        advanced_layout.addWidget(self.task_reason_label)
        advanced_layout.addWidget(QLabel("逐页解析明细："))
        advanced_layout.addWidget(self.parse_detail_view, 1)
        advanced_layout.addWidget(QLabel("合同分析详情（模式/覆盖/用量）："))
        advanced_layout.addWidget(self.analysis_detail_view, 1)
        advanced_layout.addWidget(QLabel("Agent 原始执行记录（工具/参数/结果）："))
        advanced_layout.addWidget(self.agent_raw_view, 1)
        advanced_layout.addStretch(1)
        advanced_scroll.setWidget(advanced_inner)
        adv_page_layout = QVBoxLayout(advanced_page)
        adv_page_layout.setContentsMargins(0, 0, 0, 0)
        adv_page_layout.addWidget(advanced_scroll)
        self.drawer_body.addWidget(advanced_page)

        # 抽屉头部 = 真实任务状态行（任务/阶段/耗时/进度）+ 详情页签 + 开合按钮
        self.drawer_status_label = QLabel("无进行中任务")
        self.drawer_status_label.setStyleSheet("color:#667587; font-size:12px;")
        self.drawer_progress = QProgressBar()
        self.drawer_progress.setRange(0, 100)
        self.drawer_progress.setValue(0)
        self.drawer_progress.setFixedWidth(120)
        self.drawer_progress.setFixedHeight(10)
        self.drawer_progress.hide()

        # 抽屉页签按钮（互斥；收起时隐藏）
        self.detail_tabs: list[QToolButton] = []
        for label in ("解析摘要", "执行记录", "高级详情"):
            btn = QToolButton()
            btn.setText(label)
            btn.setCheckable(True)
            btn.setStyleSheet(
                "QToolButton{padding:4px 12px; border:1px solid transparent;"
                "border-radius:3px; color:#586575; background:transparent;}"
                "QToolButton::checked{background:#eaf2fd; border-color:#b9d4f0;"
                "color:#1e619f; font-weight:600;}")
            self.detail_tabs.append(btn)
        self.detail_tabs[0].setChecked(True)
        self.drawer_toggle_btn = QPushButton("详情 ▴")
        drawer_head = QWidget()
        drawer_head_layout = QHBoxLayout(drawer_head)
        drawer_head_layout.setContentsMargins(8, 3, 8, 3)
        drawer_head_layout.setSpacing(6)
        drawer_head_layout.addWidget(self.drawer_status_label, 1)
        drawer_head_layout.addWidget(self.drawer_progress)
        for btn in self.detail_tabs:
            drawer_head_layout.addWidget(btn)
        drawer_head_layout.addWidget(self.drawer_toggle_btn)

        self.advanced_panel = QWidget()  # 底部抽屉（保持既有属性名供测试引用）
        drawer_layout = QVBoxLayout(self.advanced_panel)
        drawer_layout.setContentsMargins(0, 0, 0, 0)
        drawer_layout.setSpacing(0)
        drawer_layout.addWidget(drawer_head)
        drawer_layout.addWidget(self.drawer_body, 1)
        self.advanced_panel.setMinimumHeight(34)
        self.advanced_panel.setStyleSheet(
            "QWidget{border-top:1px solid #b9c1cc; background:#fff;}")

        # ============ 主布局：导航 ｜ [中央PDF ↔ 右侧工作区 / 底部抽屉] ============
        # 中央 PDF 与右侧工作区可拖动调宽（两侧都不可拖没）；抽屉高度可拖拽调整。
        self.work_splitter = QSplitter()
        self.work_splitter.setOrientation(Qt.Orientation.Horizontal)
        self.work_splitter.addWidget(self.compare)
        self.work_splitter.addWidget(self.right_tabs)
        self.work_splitter.setCollapsible(0, False)
        self.work_splitter.setCollapsible(1, False)
        self.work_splitter.setStretchFactor(0, 1)
        self.work_splitter.setStretchFactor(1, 1)
        self.work_splitter.setSizes([760, 560])

        self.work_v_splitter = QSplitter()
        self.work_v_splitter.setOrientation(Qt.Orientation.Vertical)
        self.work_v_splitter.addWidget(self.work_splitter)
        self.work_v_splitter.addWidget(self.advanced_panel)
        self.work_v_splitter.setCollapsible(0, False)
        self.work_v_splitter.setCollapsible(1, False)

        self.main_splitter = QSplitter()
        self.main_splitter.setOrientation(Qt.Orientation.Horizontal)
        self.main_splitter.addWidget(self.left_panel)
        right_side = QWidget()
        right_side_layout = QVBoxLayout(right_side)
        right_side_layout.setContentsMargins(0, 0, 0, 0)
        right_side_layout.setSpacing(0)
        right_side_layout.addWidget(self.error_banner)
        right_side_layout.addWidget(self.work_v_splitter, 1)
        self.main_splitter.addWidget(right_side)
        self.main_splitter.setCollapsible(1, False)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([240, 1160])

        central = QWidget()
        central_layout = QVBoxLayout(central)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)
        central_layout.addWidget(toolbar)
        central_layout.addWidget(self.main_splitter, 1)
        self.setCentralWidget(central)
        self._drawer_expanded = False

        # ---- 紧凑状态栏：导航开关 · API/Worker · 当前任务 · 进度 · 抽屉开关 ----
        self.panel_toggle_btn = QPushButton("导航")
        self.panel_toggle_btn.setCheckable(True)
        self.panel_toggle_btn.setChecked(True)
        self.panel_toggle_btn.setToolTip("显示/隐藏左侧导航（文档/操作/任务）")
        self.advanced_toggle_btn = QPushButton("底部详情")
        self.advanced_toggle_btn.setCheckable(True)
        self.advanced_toggle_btn.setChecked(False)
        self.advanced_toggle_btn.setToolTip("展开/收起底部抽屉（解析摘要/执行记录/高级详情）")
        self.api_label = QLabel("API 检查中")
        self.worker_label = QLabel("Worker 检查中")
        # 任务进度显示在底部抽屉状态行（self.progress 与 drawer_progress 同一控件，
        # 保留旧属性名供测试/历史代码引用）
        self.progress = self.drawer_progress

        status = QStatusBar()
        status.showMessage(f"数据目录 {self.manager.data_dir}", 8000)
        status.addWidget(self.panel_toggle_btn)
        status.addWidget(self.api_label)
        status.addWidget(self.worker_label)
        status.addPermanentWidget(self.advanced_toggle_btn)
        self.setStatusBar(status)
        # 默认收起底部抽屉：仅露出真实状态行与「详情▴」（此时信号尚未连接，直接调用）
        self.advanced_toggle_btn.setChecked(False)
        self._set_drawer_expanded(False)

    def _set_drawer_expanded(self, expanded: bool) -> None:
        """底部抽屉展开/收起：收起时仅保留真实状态行与「详情▴」按钮。"""
        self._drawer_expanded = bool(expanded)
        self.drawer_body.setVisible(self._drawer_expanded)
        for btn in self.detail_tabs:
            btn.setVisible(self._drawer_expanded)
        self.drawer_toggle_btn.setText("收起 ▾" if self._drawer_expanded
                                       else "详情 ▴")
        if self.advanced_toggle_btn.isChecked() != self._drawer_expanded:
            self.advanced_toggle_btn.setChecked(self._drawer_expanded)
        if not self._drawer_expanded:
            total = max(self.work_v_splitter.height(), 300)
            self.work_v_splitter.setSizes([total - 34, 34])
        else:
            total = max(self.work_v_splitter.height(), 400)
            self.work_v_splitter.setSizes([max(220, total - 200), 200])

    def _update_drawer_status(self) -> None:
        """抽屉头部状态行：与 Worker 事实状态一致（真实阶段/耗时/进度）。

        没有真实百分比时（如 Agent 按轮次推进）只显示阶段文本，不伪造数字。
        """
        task = self._find(self._tasks, self._current_task_id)
        if task is None or task["status"] not in ("queued", "running"):
            running = next((t for t in self._tasks
                            if t["status"] in ("queued", "running")), None)
            task = task if task is not None else running
        if task is None:
            self.drawer_status_label.setText("无进行中任务")
            self.drawer_progress.hide()
            return
        type_text = TASK_TYPE_TEXT.get(task.get("type"), task.get("type"))
        state_text = STATUS_TEXT.get(task["status"], task["status"])
        detail = str(task.get("progress_detail") or "").strip()
        elapsed = self._task_elapsed_text(task)
        parts = [f"{type_text} · {state_text}"]
        if elapsed:
            parts.append(elapsed)
        if task["status"] == "queued":
            parts.append("排队等待后台空闲（可取消）")
        elif detail:
            parts.append(detail)
        self.drawer_status_label.setText(" · ".join(parts))
        # 进度条仅在有真实百分比时显示（Agent 按轮次推进 → 只显示阶段文本）
        progress = task.get("progress")
        has_real_percent = (isinstance(progress, (int, float))
                            and task.get("type") in ("parse", "analyze")
                            and task["status"] in ("queued", "running"))
        if has_real_percent:
            self.drawer_progress.setValue(int(progress))
            self.drawer_progress.show()
        else:
            self.drawer_progress.hide()

    def _task_elapsed_text(self, task: dict) -> str:
        """真实耗时：运行中按 created_at 起算，结束任务按 created_at→finished_at。"""
        raw = str(task.get("created_at") or "")
        if not raw:
            return ""
        try:
            started = datetime.fromisoformat(raw)
            if started.tzinfo is not None:
                started = started.astimezone(timezone.utc).replace(tzinfo=None)
        except ValueError:
            return ""
        end_raw = str(task.get("finished_at") or "")
        if end_raw:
            try:
                ended = datetime.fromisoformat(end_raw)
                if ended.tzinfo is not None:
                    ended = ended.astimezone(timezone.utc).replace(tzinfo=None)
            except ValueError:
                return ""
            seconds = max(0, int((ended - started).total_seconds()))
        else:
            seconds = max(0, int((datetime.utcnow() - started).total_seconds()))
        if seconds < 1:
            return ""
        if seconds < 60:
            return f"已进行 {seconds}s"
        return f"已进行 {seconds // 60}m{seconds % 60:02d}s"

    def _show_drawer_detail(self, index: int) -> None:
        """切换底部抽屉页签（解析摘要/执行记录/高级详情）；收起时自动展开。"""
        self.drawer_body.setCurrentIndex(index)
        for i, btn in enumerate(self.detail_tabs):
            btn.setChecked(i == index)
        if not self._drawer_expanded:
            self._set_drawer_expanded(True)

    def _connect_signals(self) -> None:
        self.import_btn.clicked.connect(self.on_import_clicked)
        self.model_settings_btn.clicked.connect(self.on_model_settings_clicked)
        self.parse_btn.clicked.connect(self.on_parse_clicked)
        self.cancel_btn.clicked.connect(self.on_cancel_clicked)
        self.doc_list.itemSelectionChanged.connect(self.on_doc_selected)
        self.task_list.itemSelectionChanged.connect(self.on_task_selected)
        self.analyze_btn.clicked.connect(self.on_analyze_clicked)
        self.export_json_btn.clicked.connect(self.on_export_json)
        self.export_md_btn.clicked.connect(self.on_export_md)
        self.agent_run_btn.clicked.connect(self.on_agent_run_clicked)
        self.agent_goal_input.returnPressed.connect(self.on_agent_run_clicked)
        self.analysis_view.anchorClicked.connect(self.on_analysis_anchor_clicked)
        # 表格/文本定位结果统一在状态栏说明精度（块级高亮或仅页级定位）
        self.compare.locationMessage.connect(
            lambda message: self.statusBar().showMessage(message, 6000))
        # 统一工作台：工具条视图切换 + 导航/抽屉开合
        # 左侧导航：窄条 ↔ 展开（宽度恢复；窄条上展开按钮永久可见）
        self.nav_collapse_btn.clicked.connect(
            lambda: self.panel_toggle_btn.setChecked(True))
        self.panel_toggle_btn.toggled.connect(self._set_nav_expanded)
        self.advanced_toggle_btn.toggled.connect(self._set_drawer_expanded)
        self.drawer_toggle_btn.clicked.connect(
            lambda: self._set_drawer_expanded(not self._drawer_expanded))
        for index, btn in enumerate(self.detail_tabs):
            btn.clicked.connect(
                lambda _checked=False, i=index: self._show_drawer_detail(i))
        self.poller.health_updated.connect(self.on_health)
        self.poller.tasks_updated.connect(self.on_tasks)
        self.poller.documents_updated.connect(self.on_documents)
        self.poller.poll_error.connect(self.on_poll_error)
        self.runner.finished.connect(self.on_action_finished)
        self.runner.failed.connect(self.on_action_failed)
        self.manager.process_finished.connect(self.on_process_finished)
        self.manager.process_error.connect(self.on_process_error)

    def _on_tick(self) -> None:
        self._ui_ticks += 1

    # --------------------------------------------------- 窗口几何（记忆/适配）

    def _restore_window_geometry(self) -> None:
        """默认以最大化打开（用户明确要求，不再依赖上次窗口记忆）。"""
        self.showMaximized()

    def _save_window_geometry(self) -> None:
        geo = self.geometry()
        self._settings.setValue("geometry", [geo.x(), geo.y(),
                                             geo.width(), geo.height()])
        self._settings.setValue("maximized", self.isMaximized())

    # ------------------------------------------------------- 用户操作入口

    def on_model_settings_clicked(self) -> None:
        """模型配置中心：保存后立即生效（后续任务使用新模型）。"""
        from ocr_agent.gui.model_settings import ModelSettingsDialog

        dialog = ModelSettingsDialog(self)
        if dialog.exec():
            self.statusBar().showMessage(
                "模型配置已保存：后续的分析与 Agent 任务将使用新模型", 8000)

    def on_import_clicked(self) -> None:
        default_dir = REPO_ROOT / "tests" / "fixtures"
        if not default_dir.is_dir():
            default_dir = Path.home()
        path, _ = QFileDialog.getOpenFileName(self, "选择 PDF 文件", str(default_dir), "PDF (*.pdf)")
        if not path:
            return
        self.import_pdf_path(path)

    def import_pdf_path(self, path: str | Path) -> None:
        """导入指定 PDF（供按钮与自动化测试/演示共用）。"""
        self.import_btn.setEnabled(False)
        self.statusBar().showMessage(f"正在导入 {Path(path).name} …")
        self.runner.run("import", lambda: self.client.import_document(Path(path)))

    def _latest_valid_parse_task(self, doc_id: str, engine: str) -> dict | None:
        """该文档同引擎最新的有效解析任务（completed/partial，含结果）。"""
        for task in self._tasks:
            if (task.get("type") != "parse"
                    or task.get("status") not in ("completed", "partial")
                    or doc_id not in (task.get("document_ids") or [])):
                continue
            result = task.get("result") or {}
            if result.get("parse_status") not in ("completed", "partial"):
                continue
            if run_engine_matches(str(result.get("engine") or ""), engine):
                return task
        return None

    def on_parse_clicked(self) -> None:
        """启动文档解析任务；重复提交被拦截，云端引擎必须先经用户明确授权。

        - 同文档同引擎已有排队/运行中任务 → 拒绝（后端亦权威校验）；
        - 同文档同引擎已有成功结果 → 必须明确确认"重新解析"（force=true）；
        - 更换引擎（不同配置）不拦截，历史 ParseRun 全部保留。
        """
        if not self._current_document_id:
            self._show_error("请先在文档列表中选择要解析的文档", source="action")
            return
        doc = self._find(self._documents, self._current_document_id)
        if doc is None:
            self._show_error("文档信息尚未加载，请稍后重试", source="action")
            return
        doc_id = self._current_document_id
        engine = self.engine_combo.currentData()
        # ---- 重复提交守卫（界面侧初筛；后端会再做权威校验） ----
        active = any(t.get("type") == "parse"
                     and t["status"] in ("queued", "running")
                     and doc_id in (t.get("document_ids") or [])
                     and (t.get("params") or {}).get("engine", "local") == engine
                     for t in self._tasks)
        if active:
            self._show_error("该文档已有同引擎解析任务正在排队或运行，请等待完成，"
                             "不会重复提交", source="action")
            return
        params: dict = {"engine": engine}
        # ---- 已有成功结果：重新解析必须用户明确确认 ----
        done_task = self._latest_valid_parse_task(doc_id, engine)
        if done_task is not None:
            result = done_task.get("result") or {}
            when = self._task_time_text(done_task)
            if self._reparse_confirm_hook is not None:
                confirmed = bool(self._reparse_confirm_hook(done_task))
            else:
                box = QMessageBox(self)
                box.setWindowTitle("重新解析确认")
                box.setIcon(QMessageBox.Icon.Warning)
                box.setText(
                    f"该文档已有同引擎解析结果（{when}）。重新解析将重新处理整份文档，"
                    "已有结果保留为历史记录。是否继续？")
                box.setInformativeText(
                    "云端引擎会重新外发文档并可能产生费用；本地引擎会重新解析所有页面。")
                box.setStandardButtons(QMessageBox.StandardButton.Yes
                                       | QMessageBox.StandardButton.No)
                box.setDefaultButton(QMessageBox.StandardButton.No)
                confirmed = box.exec() == QMessageBox.StandardButton.Yes
            if not confirmed:
                self.statusBar().showMessage(
                    "已取消：未确认重新解析，未创建任务", 6000)
                return
            params["force"] = True  # 明确的重新解析意图，随任务记录
        # ---- 云端引擎：逐次外发授权（拒绝=零请求） ----
        if engine in ("deepseek", "mineru"):
            provider = (PROVIDER_DEEPSEEK if engine == "deepseek"
                        else PROVIDER_MINERU)
            if not self._request_cloud_consent(doc, provider, engine):
                self.statusBar().showMessage(
                    "已取消：未获得云端外发授权，未发送任何请求", 8000)
                return
            params["consent"] = {
                "granted": True,
                "provider": provider,
                "pages_count": doc["page_count"],
                "granted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        self.parse_btn.setEnabled(False)
        self.statusBar().showMessage(
            f"正在创建解析任务…")
        self.runner.run(
            "parse_task",
            lambda: self.client.create_task([doc_id],
                                            task_type="parse", params=params))

    def _choose_export_path(self, default_name: str) -> str | None:
        """导出保存路径；测试可注入 _export_path_hook 替代对话框。"""
        if self._export_path_hook is not None:
            return self._export_path_hook(default_name)
        target, _ = QFileDialog.getSaveFileName(
            self, "导出分析结果", str(Path.home() / default_name))
        return target or None

    def _save_export(self, name: str, payload: dict) -> None:
        """把 API 返回的分析结果写入用户选择的文件。"""
        default_name = (f"analysis_{self._current_document_id or 'export'}."
                        f"{'md' if name == 'export_md' else 'json'}")
        target = self._choose_export_path(default_name)
        if not target:
            self.statusBar().showMessage("已取消导出", 5000)
            return
        if name == "export_md":
            content = payload.get("markdown", "")
        else:
            content = json.dumps(payload, ensure_ascii=False, indent=2)
        Path(target).write_text(content, encoding="utf-8")
        self.statusBar().showMessage(f"已导出到 {target}", 8000)

    def _display_findings(self, data: dict) -> None:
        """在合同分析页只展示合同字段与证据（问答/Agent 结论在各自区域）。

        面向阅读的呈现：按类别列出已抽取的字段与条款；状态、校验原因等
        技术信息不进正文，真实状态仍保存在后台与导出数据中。

        只展示**当前解析运行**产生的字段结论：历史解析运行的旧结论不再混入，
        避免出现"看起来只分析了第一页"的过期结果。
        """
        all_findings = [f for f in data.get("findings", [])
                        if f.get("kind") == "field"]
        run_id = self._current_analysis_run_id()
        findings = [f for f in all_findings
                    if not run_id or f.get("parse_run_id") == run_id]
        hidden = len(all_findings) - len(findings)
        run_info = (data.get("analysis_run")
                    or getattr(self, "_analysis_run_summary", None))
        counts = summarize_findings(findings)
        self._analysis_findings = findings
        self._analysis_run_info = run_info
        self._analysis_has_results = bool(findings)
        parts = [self._analysis_body_html()]
        if run_info:
            self._write_analysis_advanced(run_info, findings, counts)
        if not findings:
            if self._analysis_state in ("done", "failed"):
                parts.append(
                    "<p>分析任务已完成（后台执行成功），但未从文档中提取到合同字段。"
                    f"<br>原因：{_esc(self._zero_fields_reason())}。</p>")
            else:
                parts.append("<p>尚未执行合同分析。点击上方“开始合同分析”。</p>")
        if hidden > 0:
            parts.append(
                f"<p><small>另有 {hidden} 条来自更早解析运行的旧结论未显示"
                "（解析结果更新后需重新执行“开始合同分析”）。</small></p>")
        self._set_html_keep_scroll(self.analysis_view, "".join(parts),
                                   follow_bottom=True)
        if findings and self._analysis_state != "failed":
            self._set_analysis_state("done", counts=counts)
        # 智能问答页同步显示当前文档的最新一次 Agent 结论；
        # 当前文档没有记录时清成占位文案——绝不残留上一份合同的答案（跨文档串显）
        agent_findings = [f for f in data.get("findings", [])
                          if f.get("kind") == "agent"]
        if agent_findings:
            self._display_agent_finding(agent_findings[-1])
        elif self._has_running_agent_task():
            self._display_agent_running(
                str(self._latest_agent_task().get("progress_detail") or ""),
                self._latest_agent_task().get("status") or "running")
        else:
            self._display_agent_placeholder()

    def _analysis_body_html(self) -> str:
        """根据最近一次渲染输入重建正文（不重新请求接口）。"""
        findings = getattr(self, "_analysis_findings", [])
        run_info = getattr(self, "_analysis_run_info", None)
        parts: list[str] = []
        if getattr(self, "_analysis_state", "") == "failed":
            parts.append("<p style='color:#8a1f1f'><b>最近一次分析失败，"
                         "以下为上一次已保存的结果。</b></p>")
        available_run = (self.compare.parse_run_id()
                         if hasattr(self.compare, "parse_run_id") else None)
        parts.append(analysis_block_html(
            findings, run_info, verbose=False,
            available_run_id=available_run))
        return "".join(parts)

    def _render_analysis_body(self) -> None:
        """重绘正文（解析结果绑定后刷新证据链接，不重新请求接口）。"""
        self._set_html_keep_scroll(self.analysis_view, self._analysis_body_html())

    def _write_analysis_advanced(self, run_info: dict, findings: list[dict],
                                 counts: dict | None = None) -> None:
        """把分析版本/模型/覆盖/失败分组写进底部抽屉「高级详情」页
        （与解析摘要分开展示，避免两个用途互相覆盖）。"""
        coverage = run_info.get("coverage_json") or run_info.get("coverage") or {}
        usage = run_info.get("usage_json") or run_info.get("usage") or {}
        counts = counts or summarize_findings(findings)
        status_counts: dict[str, int] = {}
        for finding in findings:
            status = str(finding.get("semantic_status") or "pending")
            status_counts[status] = status_counts.get(status, 0) + 1
        status_line = "、".join(
            f"{SEMANTIC_TEXT.get(status, status)} {number} 项"
            for status, number in sorted(status_counts.items()))
        timings = run_info.get("timings_json") or run_info.get("timings") or {}
        timing_line = ""
        if isinstance(timings, dict) and timings:
            timing_line = ("耗时(ms): " + " / ".join(
                f"{key} {int(value)}" for key, value in timings.items()
                if isinstance(value, (int, float))))
        scope = getattr(self, "_analysis_scope", None) or {}
        scope_line = ""
        if isinstance(scope, dict) and scope.get("analyzed_pages"):
            pages = sorted(int(page) for page in scope["analyzed_pages"])
            total = scope.get("document_page_count")
            span = f"第 {pages[0] + 1}–{pages[-1] + 1} 页"
            scope_line = (f"分析范围: 全部 {total} 页（{span}）"
                          if isinstance(total, int) and len(pages) >= total
                          else f"分析范围: {len(pages)} 页（{span}）")
            if scope.get("analyzed_nodes"):
                scope_line += f" · {scope['analyzed_nodes']} 个文本块"
        lines = [
            "== 合同分析（高级详情）==",
            f"分析版本: {run_info.get('analysis_run_id') or '-'}",
            "模式: " + MODE_TEXT.get(str(run_info.get("mode")),
                                str(run_info.get("mode")))
            + f" / 分析器: {run_info.get('analyzer') or '-'}",
            f"覆盖: 候选页 {len(coverage.get('pages_with_candidates') or [])}"
            f"/{coverage.get('pages_total')}，节点 {coverage.get('nodes_in_candidates')}"
            f"/{coverage.get('nodes_total')}",
            f"主题: 已分析 {coverage.get('groups_analyzed', '-')}"
            f"/{coverage.get('groups_total', '-')}",
            f"调用: {usage.get('calls', 0)} 次 / {usage.get('total_tokens', 0)} tokens",
            f"结论: 提取 {counts['extracted']} 项（{status_line or '无'}）",
        ]
        if scope_line:
            lines.append(scope_line)
        if timing_line:
            lines.append(timing_line)
        # 原始状态与原因保留在详情/导出，界面正文不显示技术校验说明
        detail_lines: list[str] = []
        for finding in findings:
            status = str(finding.get("semantic_status") or "pending")
            payload = finding.get("payload") or {}
            notes = payload.get("notes") or []
            if status == "supported" and not notes:
                continue
            name = payload.get("display_name") or finding.get("field_name") or "-"
            detail_lines.append(
                f"  - {name}: {SEMANTIC_TEXT.get(status, status)}")
            for note in notes[:2]:
                detail_lines.append(f"      {str(note)[:160]}")
        if detail_lines:
            lines.append("结论状态明细:")
            lines.extend(detail_lines[:40])
        if coverage.get("groups_skipped"):
            lines.append("跳过主题: " + "、".join(coverage["groups_skipped"]))
        if run_info.get("error"):
            lines.append("未完成: " + str(run_info["error"])[:300])
        self._set_text_keep_scroll(self.analysis_detail_view, "\n".join(lines))

    def _agent_tasks_for_current_doc(self) -> list[dict]:
        doc_id = self._current_document_id
        if not doc_id:
            return []
        return [t for t in self._tasks
                if t.get("type") == "agent"
                and doc_id in (t.get("document_ids") or [])]

    def _has_running_agent_task(self) -> bool:
        return any(t["status"] in ("queued", "running")
                   for t in self._agent_tasks_for_current_doc())

    def _latest_agent_task(self) -> dict:
        tasks = self._agent_tasks_for_current_doc()
        return tasks[0] if tasks else {}

    def _display_agent_placeholder(self) -> None:
        """当前文档没有 Agent 结论时的占位文案（防跨文档串显）。"""
        self._set_html_keep_scroll(
            self.agent_view,
            "<p style='color:#777'>本合同暂无智能问答记录。"
            "在上方输入问题并点「运行 Agent」。</p>")

    def _update_tab_badges(self) -> None:
        """右侧页签状态徽标：对应任务运行中时页签名追加 ⏳（轮询驱动）。"""
        labels = [("合同分析", any(t.get("type") == "analyze"
                                   and t["status"] in ("queued", "running")
                                   for t in self._tasks)),
                  ("智能问答", self._has_running_agent_task()),
                  ("识别文本", False)]
        for index, (label, running) in enumerate(labels):
            text = f"{label} ⏳" if running else label
            if self.right_tabs.tabText(index) != text:
                self.right_tabs.setTabText(index, text)

    def _display_agent_note(self, text: str) -> None:
        self.agent_run_btn.setEnabled(True)
        self._set_html_keep_scroll(
            self.agent_view,
            "<p style='color:#8a6d1f'>" + _esc(text) + "</p>")

    def _display_agent_running(self, detail: str, status: str) -> None:
        """Agent 运行中的实时状态（简短一句话，不刷工具日志；可取消）。"""
        state = "排队等待后台空闲" if status == "queued" else "正在分析"
        text = _esc(detail or f"{state}…")
        self._set_html_keep_scroll(
            self.agent_view,
            f"<p style='color:#555'>{text}（完成后此处显示答案；"
            "如需停止，请在任务列表选中该任务点「取消任务」）</p>")

    def _display_agent_finding(self, finding: dict) -> None:
        """把最新 Agent 结论渲染进智能助手区块（不显示执行过程）。"""
        answer = _esc(finding.get("value", "-"))
        semantic = SEMANTIC_TEXT.get(finding.get("semantic_status"),
                                     finding.get("semantic_status") or "-")
        goal = _esc(finding.get("question") or "")
        payload = finding.get("payload") or {}
        parts = [
            f"<small style='color:#666'>目标：{goal}</small><br>",
            f"<span style='font-size:large'><b>{answer}</b></span><br>",
            f"<small>依据状态：{_esc(semantic)}</small>",
        ]
        if isinstance(payload, dict) and payload.get("confidence"):
            confidence = CONFIDENCE_TEXT.get(str(payload["confidence"]),
                                             str(payload["confidence"]))
            parts.append(f"<small> · 置信度：{_esc(confidence)}</small>")
        if isinstance(payload, dict) and payload.get("evidence_total"):
            parts.append(
                f"<small> · 证据校验：{payload.get('evidence_verified')}"
                f"/{payload.get('evidence_total')} 条通过原文核验</small>")
        for note in (payload or {}).get("notes") or []:
            parts.append(
                f"<br><small style='color:#8a6d1f'>⚠ {_esc(str(note))[:160]}</small>")
        for ev in finding.get("evidence_records", [])[:8]:
            try:
                page = int(ev.get("page_number", 0)) + 1
            except (TypeError, ValueError):
                continue
            quote = _esc(ev.get("quote", ""))[:100]
            node_id = (ev.get("source_ids") or [""])[0]
            parts.append(
                f"<br><small style='color:#555'>📄 第 {page} 页："
                f"<i>{quote}</i> "
                f"<a href='evidence-page:{page}:{_esc(node_id)}'>查看原文</a></small>")
        self._set_html_keep_scroll(self.agent_view, "".join(parts))

    def on_analysis_anchor_clicked(self, url) -> None:
        """点击字段/条款：直接在中央 PDF 定位，右栏视图保持不变。

        有同版本节点坐标时高亮原文区域；否则只跳页并清除旧高亮，
        不把页级定位冒充精确高亮。
        """
        text = url.toString()
        if not text.startswith("evidence-page:"):
            return
        parts = text.split(":", 2)
        try:
            page_1based = int(parts[1])
        except (IndexError, ValueError):
            return
        node_id = parts[2] if len(parts) > 2 else ""
        highlighted = bool(node_id) and self.compare.locate_block(
            f"locate:{page_1based}:{node_id}")
        if highlighted:
            self.statusBar().showMessage(
                f"已在左侧 PDF 定位到第 {page_1based} 页并高亮证据原文", 6000)
        else:
            # 统一走 locate_block：清空上一处高亮，只保留页级跳转
            self.compare.locate_block(f"locate:{page_1based}:")
            self.statusBar().showMessage(
                f"已在左侧 PDF 定位到第 {page_1based} 页（仅页级定位，未伪造高亮）", 6000)

    # ------------------------------------------------------------ 合同分析

    def on_analyze_clicked(self) -> None:
        if not self._current_document_id:
            self._show_error("请先选择文档", source="action")
            return
        # 发起分析即切到右侧「合同分析」视图，进度与结果原地呈现
        self.right_tabs.setCurrentIndex(0)
        # 新一轮分析：清掉上一次的失败提示
        if getattr(self, "_error_source", "") == "analysis":
            self._clear_error()
        # 先清掉上一次的结论，避免"旧结果 + 新进度"混淆
        self._show_analysis_placeholder("running")
        params = self._analysis_task_params()
        if params is None:
            self.statusBar().showMessage("已取消合同分析", 5000)
            return
        self.analyze_btn.setEnabled(False)
        self.analysis_start_btn.setEnabled(False)
        self._set_analysis_state("creating")
        doc_id = self._current_document_id
        self.runner.run("analyze_task",
                        lambda: self.client.create_task(
                            [doc_id], task_type="analyze", params=params))

    def _analysis_task_params(self) -> dict | None:
        """分析任务参数：快速=本地抽取（零模型调用），深度=六主题大模型。

        快速档复用已有 IR 与本地规则/索引抽取，不发送任何原文、无模型等待；
        深度档明确使用外发大模型（full 档位），授权仅本次任务有效。
        两条路径在界面上如实区分，不把规则结果宣称为同等语义能力。
        """
        current = self.compare.current_result() or {}
        parse_run_id = str(current.get("parse_run_id") or "")
        if not parse_run_id:
            return {"analyze_engine": "rule", "analyze_profile": "quick"}
        doc = self._find(self._documents, self._current_document_id) or {}
        info = describe_analysis_llm_call(
            document_name=str(doc.get("original_name") or ""),
            parse_run_id=parse_run_id,
            document_id=str(self._current_document_id))
        if self._analysis_consent_hook is not None:
            choice = self._analysis_consent_hook(info)
        else:
            box = QMessageBox(self)
            box.setWindowTitle("合同分析")
            box.setIcon(QMessageBox.Icon.Question)
            box.setText("选择分析方式：快速分析使用本地抽取，深度分析调用大模型。")
            box.setInformativeText(
                "快速分析：复用已有解析结果与本地规则/索引，零模型调用、无费用、"
                "不提供深度语义理解。\n"
                "深度分析：六主题大模型语义抽取，需授权并等待模型返回。")
            box.setDetailedText("\n".join([
                f"服务商：{info['provider']}",
                f"模型：{info['model']}",
                f"接收端点：{info['endpoint']}",
                f"用途：{info['purpose']}",
                f"发送范围：{info['payload_summary']}",
                f"调用上限：最多 {info['max_calls']} 次"
                f"（单次最多约 {info['max_chars']} 字）",
                f"费用：{info['cost_note']}",
            ]))
            quick_btn = box.addButton("快速分析（本地抽取，零模型调用）",
                                      QMessageBox.ButtonRole.AcceptRole)
            deep_btn = box.addButton("深度分析（六主题大模型，需授权）",
                                     QMessageBox.ButtonRole.ActionRole)
            box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(quick_btn)
            box.exec()
            clicked = box.clickedButton()
            if clicked is quick_btn:
                choice = "rule"
            elif clicked is deep_btn:
                choice = "full"
            else:
                choice = None
        if choice is None:
            return None
        if choice in ("full", "llm"):
            return {"analyze_engine": "llm",
                    "analyze_profile": "full",
                    "analysis_llm_consent": build_analysis_consent(info)}
        return {"analyze_engine": "rule", "analyze_profile": "quick"}

    # ------------------------------------------------------------ 智能助手

    def _request_llm_consent(self, goal: str) -> dict | None:
        """Agent 大模型外发授权确认。返回授权记录（随任务保存）或 None。

        授权展示实际服务商/模型/端点/用途/发送范围/调用上限；仅对本次任务
        有效，与 OCR 云端解析的授权相互独立。
        """
        info = describe_llm_call(goal, _config.agent_max_rounds())
        if self._llm_consent_hook is not None:
            return ({"granted": True, "provider": info["provider"],
                     "model": info["model"], "goal": goal,
                     "max_rounds": info["max_rounds"],
                     "granted_at": datetime.now(timezone.utc).isoformat(
                         timespec="seconds")}
                    if self._llm_consent_hook(info) else None)
        lines = [
            f"服务商：{info['provider']}",
            f"模型：{info['model']}",
            f"接收端点：{info['endpoint']}",
            f"用途：{info['purpose']}",
            f"发送范围：{info['payload_summary']}",
            f"调用上限：最多 {info['max_rounds']} 轮（每轮一次对话调用）",
            f"费用：{info['cost_note']}",
            "授权仅对本次任务有效；拒绝后不会发出任何模型请求。",
        ]
        box = QMessageBox(self)
        box.setWindowTitle("大模型调用授权确认")
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText("运行智能助手会把目标与文档内容节选发送给大模型服务，是否同意？")
        box.setInformativeText("与云端 OCR 解析相互独立；本次任务有效。")
        box.setDetailedText("\n".join(lines))
        box.setStandardButtons(QMessageBox.StandardButton.Yes
                               | QMessageBox.StandardButton.No)
        box.setDefaultButton(QMessageBox.StandardButton.No)
        if box.exec() != QMessageBox.StandardButton.Yes:
            return None
        return {"granted": True, "provider": info["provider"],
                "model": info["model"], "goal": goal,
                "max_rounds": info["max_rounds"],
                "granted_at": datetime.now(timezone.utc).isoformat(
                    timespec="seconds")}

    def on_agent_run_clicked(self) -> None:
        goal = self.agent_goal_input.text().strip()
        if not goal:
            self._show_error("请先输入 Agent 目标", source="action")
            return
        if not self._current_document_id:
            self._show_error("请先选择文档", source="action")
            return
        consent = self._request_llm_consent(goal)
        if consent is None:
            self.agent_run_btn.setEnabled(True)
            self.statusBar().showMessage(
                "已取消：未授权大模型外发，未创建任务、未发送任何请求", 6000)
            return
        self.agent_run_btn.setEnabled(False)
        self.agent_view.setHtml(
            "<p>Agent 任务创建中…（LLM 逐轮决策 + 真实工具执行）</p>")
        self.runner.run(
            "agent_task",
            lambda: self.client.create_task(
                [self._current_document_id], task_type="agent",
                params={"goal": goal, "llm_consent": consent}))

    def _record_agent_raw(self, result: dict) -> None:
        """Agent 原始多轮记录（工具/参数/结果）写入高级详情，不删真实记录。"""
        raw_lines = []
        for step in result.get("steps") or []:
            raw_lines.append(
                f"第 {step.get('round')} 轮 | tool={step.get('tool')} | "
                f"params={step.get('params_summary')} | ok={step.get('ok')} | "
                f"result={step.get('result_summary') or step.get('error')}")
        final = result.get("final") or {}
        if final:
            raw_lines.append(
                f"final | confidence={final.get('confidence')} | "
                f"answer={final.get('answer')} | "
                f"evidence={json.dumps(final.get('evidence'), ensure_ascii=False)}")
        self._set_text_keep_scroll(self.agent_raw_view, "\n".join(raw_lines))

    def _refresh_analysis(self) -> None:
        """从 API 加载当前文档的分析结果并展示。"""
        doc_id = self._current_document_id
        if not doc_id:
            return
        self.runner.run("load_findings",
                        lambda: self.client.get_findings(doc_id))

    def on_export_json(self) -> None:
        doc_id = self._current_document_id
        if not doc_id:
            return
        self.runner.run("export_json",
                        lambda: self.client.export_analysis(doc_id, "json"))

    def on_export_md(self) -> None:
        doc_id = self._current_document_id
        if not doc_id:
            return
        self.runner.run("export_md",
                        lambda: self.client.export_analysis(doc_id, "md"))

    def _request_cloud_consent(self, doc: dict, provider: str,
                               engine: str) -> bool:
        """云端外发授权确认。返回 True 才允许提交任务；拒绝=零网络请求。"""
        if engine == "mineru":
            endpoint = "https://mineru.net/api/v4（整份 PDF 上传）"
            purpose = "云端文档解析（版面/表格/文字，MinerU V4）"
            payload_summary = f"整份 PDF 文件（{doc['original_name']}）上传至云端解析"
        else:
            endpoint = DeepSeekOcrClient().endpoint()
            purpose = "OCR 文字识别（云端多模态模型）"
            payload_summary = (f"整份文档 {doc['page_count']} 页页面图像"
                               "（base64 编码）逐页上传")
        request = CloudConsentRequest(
            provider=provider,
            endpoint=endpoint,
            purpose=purpose,
            file_name=doc["original_name"],
            file_sha256=doc["sha256"],
            pages=tuple(range(doc["page_count"])),
            payload_summary=payload_summary,
        )
        if self._cloud_consent_hook is not None:
            return bool(self._cloud_consent_hook(request))
        box = QMessageBox(self)
        box.setWindowTitle("云端外发授权确认")
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText("即将把文档页面图像上传到云端进行 OCR 识别，是否同意？")
        box.setInformativeText("授权仅对本次任务有效；拒绝后不会发出任何网络请求。")
        box.setDetailedText("\n".join(request.summary_lines()))
        box.setStandardButtons(QMessageBox.StandardButton.Yes
                               | QMessageBox.StandardButton.No)
        box.setDefaultButton(QMessageBox.StandardButton.No)
        return box.exec() == QMessageBox.StandardButton.Yes

    def on_cancel_clicked(self) -> None:
        """取消目标：工具条取消按钮由任务状态驱动（_update_action_buttons 决定）。"""
        target_id = getattr(self, "_cancel_target_task_id", None)
        if not target_id:
            self._show_error("当前没有可取消的运行中任务", source="action")
            return
        task = self._find(self._tasks, target_id) or {}
        self.cancel_btn.setEnabled(False)
        # 立即反馈：不等模型请求结束
        self.statusBar().showMessage("正在取消…（取消后本次结果不会保存）", 8000)
        if task.get("type") == "analyze":
            self._set_analysis_state("cancelling")
        self.runner.run("cancel", lambda: self.client.cancel_task(target_id))

    # ------------------------------------------------------------ 轮询回调

    def on_health(self, payload: dict) -> None:
        self._last_health = payload
        api_ready = bool(payload.get("api", {}).get("ready", False))
        worker = payload.get("worker", {})
        worker_ready = bool(worker.get("ready", False))
        self._set_ready(self.api_label, "API", api_ready)
        age = worker.get("heartbeat_age_s")
        extra = f"（心跳 {age:.1f}s 前）" if isinstance(age, (int, float)) else ""
        self._set_ready(self.worker_label, "Worker", worker_ready, extra)

    def _set_ready(self, label: QLabel, name: str, ok: bool, extra: str = "") -> None:
        """紧凑状态栏样式：API ● / Worker ○，细节放悬浮提示。"""
        state = "●" if ok else "○"
        color = "#2e8b57" if ok else "#b03030"
        label.setText(f"{name} {state}")
        label.setStyleSheet(f"color: {color}; font-weight: bold;")
        label.setToolTip(f"{name} {'就绪' if ok else '未就绪'}{extra}")

    def on_documents(self, docs: list) -> None:
        self._documents = docs
        self._rebuild_list(
            self.doc_list, docs,
            lambda d: f"{d['original_name']}（{d['page_count']} 页）",
            self._current_document_id)
        pending = self._pending_select_doc
        if pending:
            self._pending_select_doc = None
            self._select_by_id(self.doc_list, pending)

    def on_tasks(self, tasks: list) -> None:
        self._tasks = tasks
        self._rebuild_list(self.task_list, tasks, self._task_item_text, self._current_task_id)
        pending = self._pending_select_task
        if pending:
            self._pending_select_task = None
            self._select_by_id(self.task_list, pending)
        self._refresh_selected_task_summary()
        self._update_status_strip()
        self._update_analysis_state()
        self._update_action_buttons()
        self._update_tab_badges()
        self._update_parse_pill()
        if self._current_task_id:
            self.runner.run("refresh_detail",
                            lambda: self.client.get_task(self._current_task_id))  # type: ignore[arg-type]

    def _update_action_buttons(self) -> None:
        """操作按钮状态自愈：由真实任务状态推导，杜绝"卡死禁用"。

        - 未选文档时全部入口禁用；
        - 该文档的 parse/analyze/agent 任务正在排队或运行时，对应按钮禁用
          （防重复任务堆积），任务结束后自动恢复；
        - 重复解析的"已有结果确认"由提交路径负责，这里不拦截。
        """
        doc_id = self._current_document_id
        if not doc_id:
            self.parse_btn.setEnabled(False)
            self.analyze_btn.setEnabled(False)
            self.analysis_start_btn.setEnabled(False)
            selected = self._find(self._tasks, self._current_task_id)
            target = (selected if selected is not None
                      and selected["status"] in ("queued", "running") else None)
            self._cancel_target_task_id = target["id"] if target else None
            self.cancel_btn.setEnabled(target is not None)
            return

        def busy(task_type: str) -> bool:
            return any(t.get("type") == task_type
                       and t["status"] in ("queued", "running")
                       and doc_id in (t.get("document_ids") or [])
                       for t in self._tasks)

        self.parse_btn.setEnabled(not busy("parse"))
        self.analyze_btn.setEnabled(not busy("analyze"))

        # 取消按钮：可用状态由真实任务状态决定——选中任务激活则取消它，
        # 否则取消当前文档最新的激活任务；无激活任务时禁用（不猜测）。
        selected = self._find(self._tasks, self._current_task_id)
        target = None
        if selected is not None and selected["status"] in ("queued", "running"):
            target = selected
        else:
            target = next((t for t in self._tasks
                           if t["status"] in ("queued", "running")
                           and doc_id in (t.get("document_ids") or [])), None)
        self._cancel_target_task_id = target["id"] if target else None
        self.cancel_btn.setEnabled(target is not None)
        self.analysis_start_btn.setEnabled(not busy("analyze"))
        self.agent_run_btn.setEnabled(not busy("agent"))

    def _update_status_strip(self) -> None:
        """任务状态显示：底部抽屉状态行（真实阶段/耗时/进度），无假百分比。"""
        self._update_drawer_status()

    def _set_nav_expanded(self, expanded: bool) -> None:
        """左侧导航展开 ↔ 52px 窄条（窄条上展开按钮永久可见，宽度可恢复）。"""
        if expanded:
            self.left_panel.setCurrentIndex(0)
            sizes = self.main_splitter.sizes()
            if sizes and sizes[0] < 60:
                sizes[0] = self._nav_expanded_width
                self.main_splitter.setSizes(sizes)
        else:
            sizes = self.main_splitter.sizes()
            if sizes and sizes[0] > 80:
                self._nav_expanded_width = sizes[0]
            self.left_panel.setCurrentIndex(1)
            if sizes:
                sizes[0] = 52
                self.main_splitter.setSizes(sizes)

    def _current_parse_has_text(self) -> bool | None:
        """当前绑定的解析结果是否有文字（None = 无解析结果可判断）。"""
        result = self.compare.current_result()
        if not result:
            return None
        pages = result.get("pages") or {}
        if not pages:
            return None
        return any((info or {}).get("text", "").strip()
                   or (info or {}).get("blocks")
                   for info in pages.values() if isinstance(info, dict))

    def _scope_from_analyze_result(self, result: dict | None) -> dict | None:
        """分析任务结果 → 展示用"分析范围"（无有效信息时返回 None）。"""
        if not isinstance(result, dict):
            return None
        pages = result.get("analyzed_pages")
        nodes = result.get("analyzed_nodes")
        total = result.get("document_page_count")
        if not pages and not nodes:
            return None
        return {
            "analyzed_pages": list(pages or []),
            "analyzed_nodes": nodes,
            "document_page_count": total,
        }

    def _run_summary_from_analyze_result(self, result: dict | None) -> dict | None:
        """分析任务结果 → 展示用分析版本信息（模式/覆盖/用量/告警）。"""
        if not isinstance(result, dict) or not result.get("analyze_mode"):
            return None
        return {
            "mode": result.get("analyze_mode"),
            "analyzer": result.get("analyzer"),
            "coverage_json": result.get("coverage") or {},
            "usage_json": result.get("usage") or {},
            "warnings_json": result.get("warnings") or [],
            "timings_json": result.get("timings") or {},
            "error": "；".join(result.get("errors") or []) or None,
        }

    def _current_analysis_run_id(self) -> str | None:
        """当前分析结论对应的解析运行：优先最近一次分析任务，其次打开的解析结果。"""
        doc_id = self._current_document_id
        for task in self._tasks:  # 列表按创建时间降序
            if task.get("type") != "analyze":
                continue
            if doc_id and doc_id not in (task.get("document_ids") or []):
                continue
            run_id = (task.get("result") or {}).get("parse_run_id")
            if run_id:
                return str(run_id)
        result = self.compare.current_result() or {}
        run_id = result.get("parse_run_id")
        return str(run_id) if run_id else None

    def _show_analysis_placeholder(self, state: str) -> None:
        """任务进行/取消时，分析页只显示一行状态，避免"旧结果 + 新进度"混淆。"""
        text = {
            "running": "正在分析，完成后自动刷新…",
            "cancelling": "正在取消…（本次结果不会保存）",
            "cancelled": "本次分析已取消，未保存结果。",
            "failed": "分析失败，详见上方状态说明。",
        }.get(state)
        if not text:
            return
        note = ("<p><small style='color:#777'>上一次的分析结果已隐藏；"
                "如需查看请重新执行分析。</small></p>"
                if state in ("cancelled", "failed") else
                "<p><small style='color:#777'>上一次的分析结果已隐藏；"
                "本次完成后会显示最新结论。</small></p>")
        self._set_html_keep_scroll(self.analysis_view,
                                   f"<p>{text}</p>{note}")

    def _zero_fields_reason(self) -> str:
        """"分析完成但 0 字段"的如实解释：区分无文字与规则未匹配。"""
        if self._current_parse_has_text() is False:
            return ("解析结果中没有可识别文字（扫描页未运行 OCR 或页面为空），"
                    "因此没有可提取的字段")
        return ("文档文字正常（可在“文档阅读”页对照查看），但当前版本的字段提取"
                "规则未匹配到该文档的措辞——这是字段规则覆盖范围的限制，"
                "不代表 OCR 或解析失败")

    def _set_analysis_state(self, state: str, *, detail: str = "",
                            progress=None, counts=None) -> None:
        """合同分析页状态条：入口/进行中/完成/空结果/失败 均有明确反馈。

        区分"后台任务执行完成"与"业务目标达成"：任务 completed 但 0 字段时
        如实说明原因，不宣称分析成功，也不误报为 OCR 失败。
        """
        self._analysis_state = state
        label = self.analysis_state_label
        # 概览视图顶部分析按钮文案随真实状态切换
        if hasattr(self, "analyze_btn"):
            self.analyze_btn.setText("重新分析" if state in ("done", "failed",
                                                             "cancelled")
                                     else "开始分析")
        if state == "idle":
            text, color = "尚未执行合同分析", "#777777"
        elif state == "creating":
            text, color = "正在创建分析任务…", "#1f5a8a"
        elif state == "running":
            p = f" {progress:.0f}%" if isinstance(progress, (int, float)) else ""
            text = f"正在分析…{p}"
            if detail:
                text += f" · {detail}"
            color = "#1f5a8a"
        elif state == "done":
            extracted = int(counts.get("extracted", 0)) if isinstance(counts, dict) else 0
            if isinstance(counts, dict) and extracted == 0:
                text, color = (
                    f"分析任务已完成，但未提取到合同字段——{self._zero_fields_reason()}",
                    "#8a6d1f")
            else:
                text, color = "分析完成", "#2e8b57"
        elif state == "cancelling":
            text, color = "正在取消…（本次结果不会保存）", "#8a6d1f"
        elif state == "cancelled":
            text, color = "分析已取消（本次结果未保存）", "#8a6d1f"
        elif state == "failed":
            text, color = f"分析失败：{detail or '未知原因'}", "#8a1f1f"
        else:
            text, color = state, "#555555"
        label.setText(text)
        label.setStyleSheet(f"color: {color}; font-weight: bold;")

    def _update_analysis_state(self) -> None:
        """按当前文档的分析任务状态驱动分析页（不依赖任务是否被选中）。"""
        doc_id = self._current_document_id
        if not doc_id:
            return
        related = [t for t in self._tasks
                   if t.get("type") == "analyze"
                   and doc_id in (t.get("document_ids") or [])]
        if not related:
            return
        latest = related[0]  # 列表按创建时间降序，取最新一次分析
        status = latest["status"]
        key = (latest["id"], status)
        if status == "queued":
            self._set_analysis_state(
                "running", progress=0,
                detail="排队中，等待后台空闲（可点取消）")
            return
        if status in ("queued", "running"):
            if latest.get("cancel_requested"):
                self._set_analysis_state("cancelling")
            else:
                self._set_analysis_state(
                    "running", progress=latest.get("progress"),
                    detail=str(latest.get("progress_detail") or ""))
            return
        if status == "cancelled":
            # 取消是终态：每次都同步（否则界面会永远停在"正在取消"）
            if self._analysis_state != "cancelled":
                self._set_analysis_state("cancelled")
                self._show_analysis_placeholder("cancelled")
            return
        if status == "failed":
            if key not in self._analysis_tasks_seen:
                self._analysis_tasks_seen.add(key)
                reason = latest.get("stop_reason") or "未知原因"
                self._set_analysis_state("failed", detail=reason)
                # 历史失败不应抹掉已保存的结果：有结果时保留正文并提示，否则展示失败页
                if self._analysis_has_results:
                    self._show_error(
                        f"最近一次分析失败：{reason}（下方为上一次已保存的结果）",
                        source="analysis")
                    self._refresh_analysis()
                else:
                    self._display_analysis_error(reason)
            return
        result = latest.get("result") or {}
        self._analysis_scope = self._scope_from_analyze_result(result)
        self._analysis_run_summary = self._run_summary_from_analyze_result(result)
        if key not in self._analysis_tasks_seen:
            self._analysis_tasks_seen.add(key)
            self._set_analysis_state("done")
            self._refresh_analysis()  # 任务完成即刷新结果，无论其是否被选中
        elif self._analysis_state in ("running", "creating", "idle"):
            self._set_analysis_state("done")

    def _task_doc_name(self, task: dict) -> str:
        """任务所属文档的易识别名称（任务列表区分归属，防跨文档误选）。"""
        doc_ids = task.get("document_ids") or []
        if not doc_ids:
            return ""
        doc = self._find(self._documents, doc_ids[0])
        name = doc["original_name"] if doc else f"未知文档({doc_ids[0][:12]})"
        if len(name) > 18:
            name = name[:17] + "…"
        return name

    @staticmethod
    def _task_time_text(task: dict) -> str:
        """任务创建时间的本地短文本（列表区分历史任务）。"""
        raw = task.get("created_at") or ""
        try:
            moment = datetime.fromisoformat(raw)
            if moment.tzinfo is not None:
                moment = moment.astimezone()
            return moment.strftime("%m-%d %H:%M")
        except ValueError:
            return ""

    def _task_item_text(self, task: dict) -> str:
        """紧凑任务文本：类型 · 状态（进度）· 文档名 · 时间。

        文档名与时间让全局任务列表可区分归属与先后，避免跨文档误选。
        """
        status = STATUS_TEXT.get(task["status"], task["status"])
        base = f"{TASK_TYPE_TEXT.get(task['type'], task['type'])} · {status}"
        if task["status"] == "running":
            base += f" {task.get('progress', 0):.0f}%"
            if task.get("cancel_requested"):
                base += "（取消中）"
        doc_name = self._task_doc_name(task)
        if doc_name:
            base += f" · {doc_name}"
        time_text = self._task_time_text(task)
        if time_text:
            base += f" · {time_text}"
        return base

    def _rebuild_list(self, list_widget: QListWidget, items: list, text_fn, current_id: str | None) -> None:
        """按数据重建列表；内容与选择均未变化时跳过（轮询不打断滚动/选择）。"""
        desired = [text_fn(item) for item in items]
        current_texts = [list_widget.item(i).text()
                         for i in range(list_widget.count())]
        current_row = list_widget.currentRow()
        current_selected_id = (list_widget.item(current_row).data(0x0100)
                               if current_row >= 0 else None)
        if (desired == current_texts
                and current_selected_id == current_id):
            return
        list_widget.blockSignals(True)
        bar = list_widget.verticalScrollBar()
        position = bar.value()
        list_widget.clear()
        for item in items:
            widget_item = QListWidgetItem(text_fn(item))
            widget_item.setData(0x0100, item["id"])  # Qt.ItemDataRole.UserRole
            list_widget.addItem(widget_item)
            if item["id"] == current_id:
                widget_item.setSelected(True)
        bar.setValue(min(position, bar.maximum()))
        list_widget.blockSignals(False)

    def _select_by_id(self, list_widget: QListWidget, item_id: str) -> None:
        for index in range(list_widget.count()):
            item = list_widget.item(index)
            if item.data(0x0100) == item_id:
                list_widget.setCurrentItem(item)
                break

    def _refresh_selected_task_summary(self) -> None:
        task = self._find(self._tasks, self._current_task_id)
        if task is None:
            return
        self.task_status_label.setText(self._task_item_text(task))
        self.progress.setValue(int(task.get("progress", 0)))
        reason = task.get("stop_reason") or "-"
        self.task_reason_label.setText(reason)
        # 取消按钮的可用状态与取消目标由 _update_action_buttons 统一推导
        # （历史上此处直接 setEnabled 但不设置目标，造成"按钮可用点了没反应"）

    def on_poll_error(self, message: str) -> None:
        if message:
            self._show_error(f"API 通信失败：{message}", source="poll")
        elif self._error_source == "poll":
            self._clear_error()

    # ------------------------------------------------------------ 选择回调

    def on_doc_selected(self) -> None:
        selected = self.doc_list.currentItem()
        if selected is None:
            self._current_document_id = None
            self.agent_doc_label.setText("当前文档：未选择（请先在左侧选择合同）")
            self.toolbar_doc_label.setText("未选择文档")
            self._update_parse_pill()
            return
        doc_id = selected.data(0x0100)
        self._current_document_id = doc_id
        doc = self._find(self._documents, doc_id)
        if doc is None:
            self.parse_btn.setEnabled(True)
            self.analyze_btn.setEnabled(True)
            return
        size_mb = doc['size_bytes'] / (1024 * 1024)
        # 普通视图：名称/页数/大小；SHA-256 属技术信息，仅进高级详情
        self.doc_compact_label.setText(
            f"{doc['original_name']} · {doc['page_count']} 页 · {size_mb:.1f} MB")
        self.toolbar_doc_label.setText(doc['original_name'])
        self.agent_doc_label.setText(
            f"当前文档：{doc['original_name']}（{doc['page_count']} 页）")
        self.doc_info_label.setText(
            f"{doc['original_name']} · {doc['page_count']} 页 · {size_mb:.1f} MB\n"
            f"SHA-256 {doc['sha256']}")
        storage_path = doc.get("storage_path")
        if storage_path:
            self.compare.open_document(storage_path,
                                display_name=doc["original_name"])
        else:
            # 文档文件缺失：识别结果区明确回到未解析状态，不残留上一个文档内容
            self.compare.set_result(None)
        self._update_parse_pill()
        self._set_analysis_state("idle")
        self._analysis_scope = None
        self._analysis_run_summary = None
        # 切换文档：清空上一份的结果缓存，历史任务失败提示也不带到新文档
        self._analysis_has_results = False
        self._analysis_findings = []
        self._analysis_run_info = None
        if getattr(self, "_error_source", "") == "analysis":
            self._clear_error()
        # 打开文档即自动查询并加载该文档最新可用解析结果（无需翻找历史任务）；
        # 响应经 document_id 校验后才绑定，快速切换文档不会串页
        self.runner.run("load_parse_result",
                        lambda: self.client.get_parse_result(doc_id))
        self._refresh_analysis()
        self._update_action_buttons()

    def on_task_selected(self) -> None:
        selected = self.task_list.currentItem()
        if selected is None:
            self._current_task_id = None
            self.cancel_btn.setEnabled(False)
            return
        self._current_task_id = selected.data(0x0100)
        self.task_id_label.setText(self._current_task_id or "-")
        self._refresh_selected_task_summary()
        # 统一工作台：PDF 始终可见，选择任务不再切换页面
        self.runner.run("select_detail",
                        lambda: self.client.get_task(self._current_task_id))  # type: ignore[arg-type]

    # ------------------------------------------------------------ 动作回调

    def on_action_finished(self, name: str, result: object) -> None:
        if name == "import":
            self.import_btn.setEnabled(True)
            payload = result  # type: ignore[assignment]
            self.statusBar().showMessage(
                f"导入完成：{payload.get('original_name')}"
                f"（{payload.get('page_count')} 页）", 5000)  # type: ignore[union-attr]
            self._pending_select_doc = payload.get("document_id")  # type: ignore[union-attr]
            self._pending_select_task = None
        elif name == "start_task":
            self.start_btn.setEnabled(True)
            payload = result  # type: ignore[assignment]
            self.statusBar().showMessage("任务已创建，正在排队", 5000)  # type: ignore[union-attr]
            self._pending_select_task = payload.get("task_id")  # type: ignore[union-attr]
        elif name in ("cancel", "select_detail", "refresh_detail"):
            if name == "cancel":
                self.cancel_btn.setEnabled(True)
                self.statusBar().showMessage("已受理取消请求，等待任务停止", 5000)
            self._update_detail(result)
        elif name == "parse_task":
            self._update_action_buttons()
            payload = result  # type: ignore[assignment]
            self.statusBar().showMessage("解析任务已创建，正在排队", 5000)  # type: ignore[union-attr]
            self._pending_select_task = payload.get("task_id")  # type: ignore[union-attr]
        elif name == "cancel":
            payload = result if isinstance(result, dict) else {}
            cancel_state = payload.get("cancel_state")
            if cancel_state == "cancelled":
                self._set_analysis_state("cancelled")
                self._show_analysis_placeholder("cancelled")
                self.statusBar().showMessage("已取消（本次结果未保存）", 8000)
            else:
                self.statusBar().showMessage("取消请求已发送，等待后台停止…", 8000)
        elif name == "analyze_task":
            self._update_action_buttons()
            payload = result  # type: ignore[assignment]
            self.statusBar().showMessage(
                f"分析任务已创建", 5000)  # type: ignore[union-attr]
            self._pending_select_task = payload.get("task_id")  # type: ignore[union-attr]
            payload = result  # type: ignore[assignment]
            self.statusBar().showMessage(
                f"问答任务已创建", 5000)  # type: ignore[union-attr]
            self._pending_select_task = payload.get("task_id")  # type: ignore[union-attr]
        elif name == "agent_task":
            self.agent_run_btn.setEnabled(True)
            self.statusBar().showMessage("Agent 任务已创建", 5000)
            self._pending_select_task = result.get("task_id")  # type: ignore[union-attr]
        elif name == "load_findings":
            self._display_findings(result)  # type: ignore[arg-type]
        elif name == "load_parse_result":
            self._on_parse_result_loaded(result)  # type: ignore[arg-type]
        elif name == "search":
            # 检索成功：侧栏展示结果（页码 + 命中词上下文）
            self.search_btn.setEnabled(True)
            payload = result  # type: ignore[assignment]
            hits = payload.get("results", [])  # type: ignore[union-attr]
            self.search_sidebar.show_results(
                str(payload.get("query") or ""), hits)  # type: ignore[union-attr]
            self.statusBar().showMessage(f"搜索完成：{len(hits)} 条结果", 5000)
        elif name in ("export_json", "export_md"):
            self._save_export(name, result)  # type: ignore[arg-type]

    def on_action_failed(self, name: str, message: str) -> None:
        if name == "import":
            self.import_btn.setEnabled(True)
        elif name == "start_task":
            self.start_btn.setEnabled(True)
        elif name == "parse_task":
            self._update_action_buttons()
        elif name == "cancel":
            # 取消请求本身失败：如实告知（此处没有 payload，只有错误消息）
            self._set_analysis_state("cancelled")
            self._show_analysis_placeholder("cancelled")
            self.statusBar().showMessage(f"取消请求未成功：{message}", 8000)
        elif name == "analyze_task":
            self._update_action_buttons()
        elif name == "agent_task":
            self.agent_run_btn.setEnabled(True)
            # 任务创建/提交失败时智能助手区必须如实显示，绝不停留在
            # "Agent 任务创建中"的占位文案上（用户会误以为一直在执行）
            self._display_agent_note(f"任务未能创建：{message}")
        elif name == "cancel":
            self.cancel_btn.setEnabled(True)
        elif name == "search":
            self.search_btn.setEnabled(True)
        if name == "load_findings":
            # 分析结果读取失败：页面内如实显示错误，而不是停留在"暂无结果"
            self._display_analysis_error(f"分析结果读取失败：{message}")
        if name == "load_parse_result":
            # 自动加载失败不打断操作（右栏保持"未解析"占位），状态栏说明原因
            self.statusBar().showMessage(f"解析结果自动加载失败：{message}", 6000)
            return
        if name in ("refresh_detail", "select_detail"):
            # 详情刷新失败不打断操作，只记录到状态栏
            self.statusBar().showMessage(f"任务详情获取失败：{message}", 5000)
            return
        self._show_error(f"操作失败（{name}）：{message}", source="action")

    @staticmethod
    def _set_text_keep_scroll(widget, text: str) -> None:
        """内容变化时更新文本并保持滚动位置；内容未变化时不重建。"""
        if widget.toPlainText() == text:
            return
        bar = widget.verticalScrollBar()
        position = bar.value()
        widget.setPlainText(text)
        bar.setValue(min(position, bar.maximum()))

    def _set_html_keep_scroll(self, view, html: str, *,
                              follow_bottom: bool = False) -> None:
        """富文本区域统一更新策略（滚动修复根因治理）：

        - 内容未变化时不重建（轮询每秒触发也不打断阅读）；
        - 内容变化时保留用户当前滚动位置；
        - 用户已接近底部且开启跟随（如 Agent 新一轮记录到达）时跟随最新内容；
        - 首次渲染保持默认初始位置。
        """
        if getattr(view, "_last_html", None) == html:
            return
        view._last_html = html
        bar = view.verticalScrollBar()
        maximum = bar.maximum()
        near_bottom = maximum <= 0 or bar.value() >= maximum - 24
        position = bar.value()
        view.setHtml(html)
        if follow_bottom and near_bottom:
            bar.setValue(bar.maximum())
        else:
            bar.setValue(min(position, bar.maximum()))

    def _on_parse_result_loaded(self, payload: dict) -> None:
        """文档解析结果自动加载响应：校验归属后才绑定（防迟到响应串页）。"""
        if not isinstance(payload, dict):
            return
        if payload.get("document_id") != self._current_document_id:
            return  # 用户已切换文档：丢弃旧文档响应，不改写当前视图
        if not payload.get("available"):
            # 明确"未解析"状态：右栏占位文案已由 open_document 设置
            self._set_text_keep_scroll(self.result_view, "")
            return
        self._bind_parse_result(payload.get("result") or {},
                                note="已自动加载该文档的解析结果")

    def _bind_parse_result(self, result: dict, *, note: str) -> None:
        """把解析结果绑定到对照视图与摘要（仅限属于当前文档的结果）。"""
        if str(result.get("document_id") or "") not in ("", self._current_document_id):
            return
        self.compare.set_result(result)
        # 解析结果绑定后才可判断证据是否属于当前解析运行：重绘分析正文，
        # 避免旧版本证据仍带定位链接（或误标为可定位）
        if getattr(self, "_analysis_findings", None):
            self._render_analysis_body()
        self._refresh_parse_summary(result)
        self._update_parse_pill()
        if note:
            engine = str(result.get("engine") or "")
            status = str(result.get("parse_status") or "")
            suffix = ""
            if status == "partial":
                pages = result.get("page_statuses") or {}
                pending = sum(1 for s in pages.values() if s != "ok")
                suffix = f"（{pending} 页未成功，结果不完整）"
            self.statusBar().showMessage(f"{note}（引擎 {engine}）{suffix}", 6000)

    def _update_parse_pill(self) -> None:
        """工具条上的文档解析状态徽标（与真实后台一致：未解析/解析中/已解析/部分完成）。"""
        doc_id = self._current_document_id
        if not doc_id:
            self.parse_pill.setText("")
            self.parse_pill.hide()
            return
        self.parse_pill.show()
        running = any(t.get("type") == "parse"
                      and t["status"] in ("queued", "running")
                      and doc_id in (t.get("document_ids") or [])
                      for t in self._tasks)
        if running:
            self._set_parse_pill("解析中…", "#fff4cb", "#8a6d1f")
            return
        result = self.compare.current_result() or {}
        if result.get("document_id") not in (None, "", doc_id):
            self._set_parse_pill("未解析", "#f2f3f4", "#667587")
            return
        status = str(result.get("parse_status") or "")
        if status == "completed":
            self._set_parse_pill("✓ 已解析", "#e9f5e9", "#367144")
        elif status == "partial":
            self._set_parse_pill("部分完成", "#fff4cb", "#8a6d1f")
        else:
            self._set_parse_pill("未解析", "#f2f3f4", "#667587")

    def _set_parse_pill(self, text: str, bg: str, fg: str) -> None:
        self.parse_pill.setText(text)
        self.parse_pill.setStyleSheet(
            f"background:{bg}; border:1px solid {bg}; color:{fg};"
            "padding:2px 8px; border-radius:3px; font-size:11px;")
        # 识别文本视图顶部的解析按钮文案随状态切换（开始解析 / 重新解析）
        if text == "未解析":
            self.parse_btn.setText("开始解析")
        else:
            self.parse_btn.setText("重新解析")

    def _update_detail(self, task: object) -> None:
        if not isinstance(task, dict) or task.get("id") != self._current_task_id:
            return
        self.task_status_label.setText(self._task_item_text(task))
        self.progress.setValue(int(task.get("progress", 0)))
        self.task_reason_label.setText(task.get("stop_reason") or "-")
        lines = []
        last_entry = None
        for event in task.get("events", []):
            marker = event.get("to_status") or ""
            detail = str(event.get("detail", ""))
            # 相同状态+相同消息去重（重复轮次进度噪声），关键事件不被淹没
            entry = (marker, detail)
            if entry == last_entry:
                continue
            last_entry = entry
            lines.append(f"{event.get('at', '')}  [{marker}]  {detail}")
        self._set_text_keep_scroll(self.events_view, "\n".join(lines))
        # 取消按钮状态由 _update_action_buttons 统一按真实任务状态推导
        self._update_action_buttons()

        result = task.get("result")
        task_docs = task.get("document_ids") or []
        belongs_to_current = (not task_docs
                              or self._current_document_id in task_docs)
        if isinstance(result, dict) and result.get("type") == "parse":
            self._refresh_parse_summary(result)
            if not belongs_to_current:
                # 任务属于其他文档：高级详情可看该任务摘要，但当前文档的
                # 识别结果区绝不改写（防止跨文档串结果）
                self.statusBar().showMessage(
                    "该解析任务属于其他文档，当前文档的识别结果保持不变", 5000)
                return
            if not (result.get("pages") or {}):
                # 解析任务未产生逐页结果（失败/早期取消）：不覆盖已有对照内容
                self.statusBar().showMessage(
                    "该解析任务没有产生可用结果"
                    f"（原因：{task.get('stop_reason') or result.get('error') or '无逐页数据'}）",
                    6000)
                return
            self._bind_parse_result(result, note="")
            # 解析完成只做一次性状态栏提示，绝不切换页签：
            # 用户当前页面不得被后台任务刷新覆盖（可点击任务或切换到识别对照页）
            if (result.get("parse_status") in ("completed", "partial")
                    and task["id"] not in self._parse_done_notified):
                self._parse_done_notified.add(task["id"])
                if result.get("parse_status") == "partial":
                    pages = result.get("page_statuses") or {}
                    bad = sum(1 for s in pages.values() if s != "ok")
                    self.statusBar().showMessage(
                        f"解析部分完成：{bad} 页未成功，结果不完整（可在“文档阅读”页查看已识别内容）",
                        8000)
                else:
                    self.statusBar().showMessage(
                        "解析已完成：识别结果已加载，可在“文档阅读”页对照查看", 8000)
        elif isinstance(result, dict) and result.get("type") == "analyze":
            if task.get("status") == "cancelled":
                self._set_analysis_state("cancelled")
                return
            if task.get("status") == "failed":
                # 失败必须显示真实原因，不得停留在"暂无分析结果"
                self._display_analysis_error(
                    task.get("stop_reason") or "未知原因")
            else:
                self._analysis_scope = (self._scope_from_analyze_result(result)
                                        or self._analysis_scope)
                self._analysis_run_summary = self._run_summary_from_analyze_result(result)
                self._refresh_analysis()
        elif isinstance(result, dict) and result.get("type") == "agent":
            # 执行过程不进普通界面：原始多轮记录入高级详情；
            # 结论经 findings 落库后在智能助手区展示
            self._record_agent_raw(result)
            if result.get("finding_id"):
                self._refresh_analysis()  # Agent 答案已作为 finding 落库
            elif result.get("status") == "needs_human":
                self._display_agent_note(
                    "需要人工处理：" + (task.get("stop_reason")
                                       or result.get("stop_reason") or "未知原因"))
            elif result.get("status") == "cancelled":
                self._display_agent_note("本次运行已取消")
            elif result.get("status") == "failed":
                self._display_agent_note(
                    "未能完成：" + (result.get("stop_reason") or "未知原因"))
        elif (task.get("type") == "agent"
              and task["status"] in ("queued", "running")):
            # 运行中：智能助手区显示实时状态（进度明细），不刷工具日志
            self._display_agent_running(
                str(task.get("progress_detail") or ""), task["status"])
        elif task.get("type") == "agent" and not isinstance(result, dict):
            # 失败/取消但无 result 载荷（引擎前置校验失败等）：
            # 同样必须在智能助手区如实显示原因，不允许停留在"任务创建中"
            reason = task.get("stop_reason") or "未知原因"
            if task["status"] == "cancelled":
                self._display_agent_note("本次运行已取消")
            elif task["status"] == "needs_human":
                self._display_agent_note(f"需要人工处理：{reason}")
            else:
                self._display_agent_note(f"未能完成：{reason}")
        else:
            # 非解析任务（模拟/分析/问答/Agent）：只清空任务摘要，
            # 不清空当前识别结果——用户可能正在对照查看
            self._set_text_keep_scroll(self.result_view, "")

    def _refresh_parse_summary(self, result: dict) -> None:
        """解析摘要（用户向）：成功/部分/失败、文本覆盖、需关注的页面。

        逐页技术细节（内容块数/坐标空间）写入底部抽屉「高级详情」页。
        """
        pages = result.get("pages") or {}
        ok_pages = [int(p) for p, info in pages.items()
                    if isinstance(info, dict) and info.get("status") == "ok"]
        empty_pages = [int(p) for p, info in pages.items()
                       if isinstance(info, dict) and info.get("status") == "ok"
                       and not str(info.get("text") or "").strip()
                       and not (info.get("blocks") or [])]
        failed_pages = sorted(int(p) for p, info in pages.items()
                              if isinstance(info, dict)
                              and info.get("status") not in ("ok",))
        chars = sum(len((info or {}).get("text") or "")
                    for info in pages.values() if isinstance(info, dict))
        status = str(result.get("parse_status") or "-")
        engine = str(result.get("engine") or "-")
        if status == "completed":
            state = "解析成功"
        elif status == "partial":
            state = f"解析部分完成（{len(ok_pages)}/{len(pages)} 页成功）"
        elif status == "failed":
            state = "解析失败"
        else:
            state = f"解析状态 {status}"
        lines = [
            f"{state} · {len(ok_pages)}/{len(pages)} 页有文字"
            f" · 文本约 {chars:,} 字 · 引擎 {engine}",
        ]
        attention = []
        for page in failed_pages:
            info = pages.get(str(page)) or {}
            notes = "；".join(str(n) for n in (info.get("notes") or []))
            reason = notes or str(info.get("error") or "识别失败")
            attention.append(f"第 {page + 1} 页：{reason[:80]}")
        for page in empty_pages:
            attention.append(f"第 {page + 1} 页：空页（未识别到文字）")
        pending = [int(p) for p, info in pages.items()
                   if isinstance(info, dict) and info.get("status") == "ocr_pending"]
        if pending:
            attention.append(f"第 {', '.join(str(p + 1) for p in pending)} 页："
                             "尚未识别（需要 OCR 引擎）")
        if attention:
            lines.append("需关注：" + "；".join(attention[:6])
                         + (" 等" if len(attention) > 6 else ""))
        if not chars and status in ("completed", "partial"):
            lines.append("⚠ 未提取到任何文字：扫描件需要先执行 OCR（云端解析需授权），"
                         "不能据此回答合同内容")
        if result.get("error"):
            lines.append(f"说明: {result['error']}")
        self._set_text_keep_scroll(self.result_view, "\n".join(lines))

        # 逐页技术细节 → 高级详情页
        quality = result.get("quality") or {}
        coordinate = (quality.get("coordinate") or {}) if isinstance(quality, dict) else {}
        detail = [
            f"解析运行: {result.get('parse_run_id')}（{result.get('parse_status')}）",
            f"坐标: {coordinate.get('status', 'unverified')}"
            f"（{coordinate.get('space') or '未使用'}）"
            + (f" · {coordinate.get('reason')}" if coordinate.get("reason") else ""),
        ]
        for page, info in sorted(pages.items(), key=lambda kv: int(kv[0])):
            notes = "；".join(info.get("notes") or [])
            detail.append(f"第 {page} 页 [{info.get('status')}] "
                          f"内容块 {info.get('nodes')} 个"
                          + (f" · 提示: {notes}" if notes else ""))
        self._set_text_keep_scroll(self.parse_detail_view, "\n".join(detail))

    def _display_analysis_error(self, reason: str) -> None:
        """在合同分析页如实展示失败原因（红字）。"""
        self._set_analysis_state("failed", detail=reason)
        self.analysis_view.setHtml(
            "<h2 style='color:#8a1f1f'>合同分析失败</h2>"
            f"<p style='color:#8a1f1f'>{_esc(reason)}</p>"
            "<p>请检查该文档的解析结果后重试“开始合同分析”。</p>")

    def on_process_finished(self, name: str, code: int, status: str) -> None:
        if self._closing:
            return
        self._show_error(
            f"{name} 进程已退出（code={code}）；相关功能暂不可用，请重启应用。",
            source="process",
        )

    def on_process_error(self, name: str, error: str) -> None:
        if self._closing:
            return
        self._show_error(f"{name} 进程异常：{error}", source="process")

    def _show_error(self, message: str, *, source: str) -> None:
        self._error_source = source
        self.error_banner.setText(message)
        self.error_banner.show()

    def _clear_error(self) -> None:
        self._error_source = ""
        self.error_banner.clear()
        self.error_banner.hide()

    # ------------------------------------------------------------ 工具/关闭

    def _find(self, items: list, item_id: str | None) -> dict | None:
        if not item_id:
            return None
        for item in items:
            if item["id"] == item_id:
                return item
        return None

    # 供自动化测试观察
    def ui_ticks(self) -> int:
        return self._ui_ticks

    def api_ready_flag(self) -> bool:
        return bool(self._last_health.get("api", {}).get("ready", False))

    def worker_ready_flag(self) -> bool:
        return bool(self._last_health.get("worker", {}).get("ready", False))

    def error_text(self) -> str:
        return self.error_banner.text()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        self._closing = True
        self._save_window_geometry()
        self.poller.stop()
        self.manager.stop()
        self.client.close()
        event.accept()
