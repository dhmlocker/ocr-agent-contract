"""配置中心对话框（任务包 8 重设计）。

两大配置类别：
1. **文档识别与解析**——按引擎动态展示配置项（DeepSeek-OCR / MinerU /
   本地 PaddleOCR），各引擎按其真实接口设计，不共用同一模板；
2. **智能理解模型**——合同分析与智能问答默认共用同一模型，三种来源
   （本机 Ollama / 远程 Ollama / 云端兼容接口），云端工具调用能力单独探测。

边界：
- Ollama 模型自动发现只读取 /api/tags，绝不下载模型；
- Ollama 语言模型不是 OCR 引擎——本对话框不混同解析配置与语言模型配置；
- 连接测试由用户主动触发；云端工具调用探测单独发送带工具定义的极小请求。
"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ocr_agent import model_config
from ocr_agent.model_config import (
    DEFAULT_LOCAL_OLLAMA,
    ModelConfigError,
    PARSE_ENGINE_FIELDS,
    PARSE_ENGINE_LABELS,
    PARSE_ENGINES,
)

_LLM_KIND_LABELS = [("local_ollama", "本机 Ollama"),
                    ("remote_ollama", "远程 Ollama"),
                    ("cloud", "云端兼容接口（Spark 等）")]
_LLM_KIND_BY_LABEL = {label: kind for kind, label in _LLM_KIND_LABELS}
_LLM_KIND_LABEL_BY_KIND = {kind: label for kind, label in _LLM_KIND_LABELS}


class _LlmTab(QWidget):
    """智能理解模型（合同分析 + 智能问答共用）。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.test_result: dict | None = None
        self.tools_result: dict | None = None

        layout = QVBoxLayout(self)
        note = QLabel(
            "合同分析与智能问答默认共用此模型（Agent 需要模型支持工具调用）。")
        note.setStyleSheet("color:#555;")
        layout.addWidget(note)

        source_box = QGroupBox("模型来源")
        form = QFormLayout(source_box)
        self.kind_combo = QComboBox()
        for _kind, label in _LLM_KIND_LABELS:
            self.kind_combo.addItem(label)
        form.addRow("来源", self.kind_combo)
        self.provider_input = QLineEdit()
        self.provider_input.setPlaceholderText(
            "自定义名称，仅用于展示标识（如 \"硅基流动\");不据此判断协议")
        form.addRow("服务商", self.provider_input)
        self.base_url_input = QLineEdit()
        form.addRow("服务地址", self.base_url_input)
        model_row = QHBoxLayout()
        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        model_row.addWidget(self.model_combo, 1)
        self.discover_btn = QPushButton("发现模型")
        self.discover_btn.setToolTip("读取 Ollama 已安装模型列表（不下载任何模型）")
        model_row.addWidget(self.discover_btn)
        form.addRow("模型", model_row)
        self.api_key_input = QLineEdit()
        self.api_key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_input.setPlaceholderText("仅云端接口需要；保存后进入凭据存储，不落明文文件")
        form.addRow("API Key", self.api_key_input)
        layout.addWidget(source_box)

        test_row = QHBoxLayout()
        self.test_btn = QPushButton("测试连接")
        test_row.addWidget(self.test_btn)
        self.tools_btn = QPushButton("检测工具调用")
        self.tools_btn.setToolTip("发送一个带工具定义的极小请求，"
                                  "验证模型是否真正兼容 Agent 工具调用（云端产生极小费用）")
        test_row.addWidget(self.tools_btn)
        self.result_label = QLabel("")
        self.result_label.setWordWrap(True)
        test_row.addWidget(self.result_label, 1)
        layout.addLayout(test_row)

        self.hint_label = QLabel("")
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet("color:#8a6d1f;")
        layout.addWidget(self.hint_label)
        layout.addStretch(1)

        self.kind_combo.currentTextChanged.connect(self._on_kind_changed)
        self.discover_btn.clicked.connect(self._on_discover)
        self.test_btn.clicked.connect(self._on_test)
        self.tools_btn.clicked.connect(self._on_tools_probe)
        self._on_kind_changed(self.kind_combo.currentText())

    def current_kind(self) -> str:
        return _LLM_KIND_BY_LABEL.get(self.kind_combo.currentText(), "cloud")

    def load_current(self, entry: dict | None) -> None:
        if not entry:
            self.kind_combo.setCurrentText(_LLM_KIND_LABELS[0][1])
            self.base_url_input.setText(DEFAULT_LOCAL_OLLAMA)
            self.model_combo.setCurrentText("")
            self.api_key_input.clear()
            self._on_kind_changed(self.kind_combo.currentText())
            return
        kind = str(entry.get("kind") or "local_ollama")
        self.kind_combo.setCurrentText(_LLM_KIND_LABEL_BY_KIND.get(kind,
                                                                    _LLM_KIND_LABELS[0][1]))
        self.base_url_input.setText(str(entry.get("base_url") or ""))
        self.model_combo.setCurrentText(str(entry.get("model") or ""))
        self.provider_input.setText(str(entry.get("provider") or ""))
        if kind == "cloud":
            self.api_key_input.setPlaceholderText("已保存（留空沿用；输入新值将覆盖）")
        self._on_kind_changed(self.kind_combo.currentText())

    def _on_kind_changed(self, label: str) -> None:
        kind = _LLM_KIND_BY_LABEL.get(label, "cloud")
        is_ollama = kind in ("local_ollama", "remote_ollama")
        self.discover_btn.setEnabled(True)  # Ollama=/api/tags；云端=/v1/models
        self.tools_btn.setEnabled(True)  # 工具调用测试对所有来源开放（adapter 统一）
        self.api_key_input.setEnabled(kind == "cloud")
        # 地址随来源切换清理（任务修复）：云端不得残留 Ollama 本地默认地址；
        # 用户自填的非默认地址跨来源保留（可能是用户有意复用的地址）。
        previous = getattr(self, "_last_kind", None)
        current_url = self.base_url_input.text().strip()
        url_is_ollama_default = (current_url == DEFAULT_LOCAL_OLLAMA
                                 or current_url == "")
        url_is_ollama_signature = ":11434" in current_url
        crossed = previous is not None and previous != kind
        if is_ollama and not self.provider_input.text().strip():
            self.provider_input.setText("Ollama")
        if kind == "local_ollama":
            if not current_url or (crossed and url_is_ollama_signature):
                self.base_url_input.setText(DEFAULT_LOCAL_OLLAMA)
        elif kind == "remote_ollama":
            if crossed and (url_is_ollama_default or not current_url):
                self.base_url_input.clear()
                self.base_url_input.setPlaceholderText(
                    "远程 Ollama 服务地址，如 http://192.168.1.20:11434")
        else:  # cloud：绝不默认填 Ollama 本地地址
            if crossed and (url_is_ollama_default or url_is_ollama_signature
                            or not current_url):
                self.base_url_input.clear()
                self.base_url_input.setPlaceholderText(
                    "云端接口地址（OpenAI 兼容），如 https://api.siliconflow.cn/v1")
        if not is_ollama:
            self.model_combo.clear()
        self._last_kind = kind
        self.test_result = None
        self._update_hint()

    def _on_discover(self) -> None:
        kind = self.current_kind()
        current = self.model_combo.currentText()
        try:
            if kind in ("local_ollama", "remote_ollama"):
                models = model_config.list_ollama_models(
                    self.base_url_input.text())
                names = [m["name"] for m in models]
            else:
                # 云端：OpenAI 兼容 GET /v1/models；不支持的服务商会明确报错
                saved_key = model_config._load_secret("llm")
                names = model_config.list_cloud_models(
                    self.base_url_input.text(),
                    self.api_key_input.text() or saved_key or "")
        except ModelConfigError as exc:
            self.result_label.setStyleSheet("color:#8a1f1f;")
            self.result_label.setText(f"发现失败：{exc.message}")
            return
        self.model_combo.clear()
        for name in names:
            self.model_combo.addItem(name)
        if current:
            index = self.model_combo.findText(current)
            self.model_combo.setCurrentIndex(index if index >= 0 else 0)
        elif self.model_combo.count():
            self.model_combo.setCurrentIndex(0)
        self.result_label.setStyleSheet("color:#2e8b57;")
        if kind in ("local_ollama", "remote_ollama"):
            self.result_label.setText(
                f"发现 {len(names)} 个已安装模型（未下载任何模型）。")
        else:
            self.result_label.setText(f"发现 {len(names)} 个云端模型。")

    def _collect(self) -> dict:
        return {"kind": self.current_kind(),
                "base_url": self.base_url_input.text().strip(),
                "model": self.model_combo.currentText().strip(),
                "api_key": self.api_key_input.text(),
                "provider_name": self.provider_input.text().strip()}

    def _on_test(self) -> None:
        collected = self._collect()
        self.test_btn.setEnabled(False)
        self.result_label.setStyleSheet("color:#555;")
        self.result_label.setText("测试中…")
        try:
            saved_key = model_config._load_secret("llm")
            api_key = collected["api_key"] or (saved_key if collected["kind"] == "cloud" else "")
            self.test_result = model_config.test_connection(
                collected["kind"], collected["base_url"], collected["model"],
                api_key=api_key)
        except ModelConfigError as exc:
            self.test_result = {"ok": False, "message": exc.message,
                                "tools": None, "context_length": None}
        finally:
            self.test_btn.setEnabled(True)
        ok = bool((self.test_result or {}).get("ok"))
        self.result_label.setStyleSheet("color:#2e8b57;" if ok else "color:#8a1f1f;")
        self.result_label.setText((self.test_result or {}).get("message") or "")
        self._update_hint()

    def _on_tools_probe(self) -> None:
        """工具调用能力探测（所有来源开放；经统一 adapter 发送真实 tools 请求）。"""
        from ocr_agent.llm_providers import get_adapter

        collected = self._collect()
        self.tools_btn.setEnabled(False)
        self.result_label.setStyleSheet("color:#555;")
        self.result_label.setText("工具调用探测中…")
        try:
            saved_key = model_config._load_secret("llm")
            api_key = collected["api_key"] or (saved_key if collected["kind"] == "cloud" else "")
            adapter = get_adapter(collected["kind"])
            self.tools_result = adapter.probe_tool_call(
                collected["base_url"], collected["model"], api_key)
        except ModelConfigError as exc:
            self.tools_result = {"ok": False, "tools": None, "message": exc.message}
        finally:
            self.tools_btn.setEnabled(True)
        result = self.tools_result or {}
        ok = bool(result.get("ok"))
        tools = result.get("tools")
        self.result_label.setStyleSheet(
            "color:#2e8b57;" if (ok and tools) else
            "color:#8a1f1f;" if not ok else "color:#8a6d1f;")
        text = result.get("message") or ""
        if ok and tools is False:
            text += " Agent 工具调用不可用。"
        self.result_label.setText(text)
        if ok:
            self.test_result = {"ok": True, "message": "连接正常。",
                                "tools": tools, "context_length": None}
        self._update_hint()

    def _update_hint(self) -> None:
        result = self.test_result or {}
        if result.get("tools") is False:
            self.hint_label.setText(
                "⚠ 当前模型不具备工具调用能力：Agent 将无法选择和执行工具，"
                "保存后 Agent 不会显示为完全可用。请选择支持 tools 的模型。")
        else:
            self.hint_label.setText("")

    def save(self) -> None:
        collected = self._collect()
        model_config.save_config("llm", kind=collected["kind"],
                                 base_url=collected["base_url"],
                                 model=collected["model"],
                                 api_key=collected["api_key"],
                                 provider_name=collected["provider_name"])


class _ParseEngineTab(QWidget):
    """文档识别与解析引擎：按引擎动态展示配置项（不共用同一模板）。

    任务包 8：内置三引擎 + 用户自定义视觉引擎实例（增/删/编辑/持久化）。
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        note = QLabel(
            "配置各解析/OCR 引擎的连接参数。当前任务使用哪个引擎由识别文本视图的"
            "引擎下拉决定（逐次任务选择）；云端上传始终逐次弹窗授权。")
        note.setWordWrap(True)
        note.setStyleSheet("color:#555;")
        layout.addWidget(note)

        engine_row = QHBoxLayout()
        engine_row.addWidget(QLabel("引擎类型"))
        self.engine_combo = QComboBox()
        for engine in PARSE_ENGINES:
            self.engine_combo.addItem(PARSE_ENGINE_LABELS[engine], engine)
        engine_row.addWidget(self.engine_combo, 1)
        layout.addLayout(engine_row)

        self.stack = QStackedWidget()
        self._inputs: dict[str, dict[str, QWidget]] = {}
        for engine in PARSE_ENGINES:
            page = QWidget()
            form = QFormLayout(page)
            inputs: dict[str, QWidget] = {}
            for field_name, rule in PARSE_ENGINE_FIELDS[engine].items():
                if rule.get("secret"):
                    input_widget = QLineEdit()
                    input_widget.setEchoMode(QLineEdit.EchoMode.Password)
                    input_widget.setPlaceholderText(
                        "已保存（留空沿用；输入新值将覆盖）")
                    form.addRow(rule["label"], input_widget)
                    inputs[field_name] = input_widget
                elif field_name == "enable_table":
                    input_widget = QCheckBox("启用表格识别")
                    input_widget.setChecked(bool(rule.get("default")))
                    form.addRow(rule["label"], input_widget)
                    inputs[field_name] = input_widget
                elif field_name.startswith("paddle_"):
                    input_widget = QLineEdit()
                    browse = QPushButton("浏览…")

                    def _browse(line=input_widget):
                        chosen, _ = QFileDialog.getOpenFileName(
                            self, "选择文件", "",
                            "可执行文件/脚本 (*.exe *.py);;所有文件 (*)")
                        if chosen:
                            line.setText(chosen)

                    browse.clicked.connect(_browse)
                    row = QHBoxLayout()
                    row.addWidget(input_widget, 1)
                    row.addWidget(browse)
                    container = QWidget()
                    container.setLayout(row)
                    form.addRow(rule["label"], container)
                    inputs[field_name] = input_widget
                else:
                    input_widget = QLineEdit()
                    default = rule.get("default")
                    if default:
                        input_widget.setPlaceholderText(str(default))
                    form.addRow(rule["label"], input_widget)
                    inputs[field_name] = input_widget
            self._inputs[engine] = inputs
            self.stack.addWidget(page)
        layout.addWidget(self.stack, 1)

        test_row = QHBoxLayout()
        self.test_btn = QPushButton("测试连接")
        test_row.addWidget(self.test_btn)
        self.result_label = QLabel("")
        self.result_label.setWordWrap(True)
        test_row.addWidget(self.result_label, 1)
        layout.addLayout(test_row)
        layout.addStretch(1)

        self.engine_combo.currentIndexChanged.connect(self.stack.setCurrentIndex)
        self.engine_combo.currentIndexChanged.connect(self._load_engine_fields)
        self.test_btn.clicked.connect(self._on_test)
        self._load_engine_fields(0)

        # ---- 自定义视觉引擎实例管理（增/删/编辑，持久化在数据目录） ----
        custom_box = QGroupBox("自定义视觉引擎（OpenAI 兼容，页级定位）")
        custom_layout = QVBoxLayout(custom_box)
        ce_row = QHBoxLayout()
        self.custom_combo = QComboBox()
        self.custom_combo.addItem("— 新增 —", "")
        for inst in model_config.list_custom_parse_engines():
            self.custom_combo.addItem(inst.get("display_name") or inst["id"],
                                      inst["id"])
        ce_row.addWidget(self.custom_combo, 1)
        self.custom_delete_btn = QPushButton("删除")
        ce_row.addWidget(self.custom_delete_btn)
        custom_layout.addLayout(ce_row)
        ce_form = QFormLayout()
        self.ce_name_input = QLineEdit()
        self.ce_name_input.setPlaceholderText("引擎显示名称")
        self.ce_base_input = QLineEdit()
        self.ce_base_input.setPlaceholderText("OpenAI 兼容接口地址（含 /v1）")
        self.ce_model_input = QLineEdit()
        self.ce_model_input.setPlaceholderText("视觉模型 ID（如 Qwen/Qwen2.5-VL）")
        self.ce_key_input = QLineEdit()
        self.ce_key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.ce_key_input.setPlaceholderText("API Key（存凭据管理器）")
        ce_form.addRow("名称", self.ce_name_input)
        ce_form.addRow("服务地址", self.ce_base_input)
        ce_form.addRow("模型 ID", self.ce_model_input)
        ce_form.addRow("API Key", self.ce_key_input)
        custom_layout.addLayout(ce_form)
        ce_btn_row = QHBoxLayout()
        self.ce_save_btn = QPushButton("保存自定义引擎")
        self.ce_vision_btn = QPushButton("图片输入测试")
        self.ce_vision_btn.setToolTip(
            "发送一张红色画布图片验证模型视觉能力（回答应包含 red）")
        ce_btn_row.addWidget(self.ce_save_btn)
        ce_btn_row.addWidget(self.ce_vision_btn)
        custom_layout.addLayout(ce_btn_row)
        self.ce_result_label = QLabel("")
        self.ce_result_label.setWordWrap(True)
        custom_layout.addWidget(self.ce_result_label)
        layout.addWidget(custom_box)

        self.custom_combo.currentIndexChanged.connect(self._on_custom_selected)
        self.custom_delete_btn.clicked.connect(self._on_custom_delete)
        self.ce_save_btn.clicked.connect(self._on_custom_save)
        self.ce_vision_btn.clicked.connect(self._on_custom_vision_test)

    def _on_custom_selected(self, index: int) -> None:
        engine_id = self.custom_combo.currentData()
        if not engine_id:
            for w in (self.ce_name_input, self.ce_base_input,
                      self.ce_model_input, self.ce_key_input):
                w.clear()
            return
        instance = model_config.get_custom_parse_engine(engine_id)
        if instance:
            self.ce_name_input.setText(instance.get("display_name") or "")
            self.ce_base_input.setText(instance.get("api_base") or "")
            self.ce_model_input.setText(instance.get("model_id") or "")
            self.ce_key_input.clear()

    def _on_custom_save(self) -> None:
        from ocr_agent.parsing import ocr_registry

        display_name = self.ce_name_input.text().strip()
        api_base = self.ce_base_input.text().strip()
        model_id = self.ce_model_input.text().strip()
        api_key = self.ce_key_input.text()
        engine_id = self.custom_combo.currentData()
        try:
            if engine_id:
                instance = ocr_registry.update_custom_engine(
                    engine_id, display_name=display_name, api_base=api_base,
                    model_id=model_id, api_key=api_key)
            else:
                instance = ocr_registry.add_custom_engine(
                    display_name=display_name or api_base,
                    api_base=api_base, model_id=model_id, api_key=api_key)
        except ModelConfigError as exc:
            self.ce_result_label.setStyleSheet("color:#8a1f1f;")
            self.ce_result_label.setText(exc.message)
            return
        self._refresh_custom_combo(engine_id)
        self.ce_result_label.setStyleSheet("color:#2e8b57;")
        self.ce_result_label.setText(
            f"已保存（engine_id: {instance['id']}），重启后引擎下拉可用。")

    def _on_custom_delete(self) -> None:
        from ocr_agent.parsing import ocr_registry

        engine_id = self.custom_combo.currentData()
        if not engine_id:
            return
        ocr_registry.delete_custom_engine(engine_id)
        self._refresh_custom_combo("")
        self.ce_result_label.setText("已删除（凭据引用已清理）。")

    def _on_custom_vision_test(self) -> None:
        from ocr_agent.parsing.custom_ocr import test_custom_engine_vision

        api_base = self.ce_base_input.text().strip()
        model_id = self.ce_model_input.text().strip()
        api_key = self.ce_key_input.text().strip()
        if not api_base or not model_id:
            self.ce_result_label.setStyleSheet("color:#8a1f1f;")
            self.ce_result_label.setText("请先填写服务地址与模型 ID")
            return
        self.ce_vision_btn.setEnabled(False)
        self.ce_result_label.setStyleSheet("color:#555;")
        self.ce_result_label.setText("图片输入测试中…")
        try:
            result = test_custom_engine_vision(api_base, model_id, api_key)
        except Exception as exc:  # noqa: BLE001
            result = {"ok": False, "vision": False,
                      "message": f"{type(exc).__name__}: {exc}"}
        finally:
            self.ce_vision_btn.setEnabled(True)
        ok = result.get("ok") and result.get("vision")
        self.ce_result_label.setStyleSheet(
            "color:#2e8b57;" if ok else "color:#8a1f1f;")
        self.ce_result_label.setText(result.get("message") or "")

    def _refresh_custom_combo(self, select_id: str = "") -> None:
        self.custom_combo.clear()
        self.custom_combo.addItem("— 新增 —", "")
        for inst in model_config.list_custom_parse_engines():
            self.custom_combo.addItem(inst.get("display_name") or inst["id"],
                                      inst["id"])
        if select_id:
            index = self.custom_combo.findData(select_id)
            self.custom_combo.setCurrentIndex(index if index >= 0 else 0)

    def _engine(self) -> str:
        return self.engine_combo.currentData() or PARSE_ENGINES[0]

    def _load_engine_fields(self, index: int) -> None:
        engine = PARSE_ENGINES[index]
        saved = model_config.load_config().get("parse_engine") or {}
        saved = saved if saved.get("engine") == engine else {}
        for field_name, widget in self._inputs[engine].items():
            rule = PARSE_ENGINE_FIELDS[engine][field_name]
            if rule.get("secret"):
                stored = model_config.parse_engine_field(engine, field_name)
                if stored:
                    widget.setPlaceholderText("已保存（留空沿用；输入新值将覆盖）")
                continue
            value = saved.get(field_name, rule.get("default"))
            if isinstance(widget, QCheckBox):
                widget.setChecked(bool(value))
            elif isinstance(value, str) and value:
                widget.setText(value)

    def _collect(self) -> dict:
        engine = self._engine()
        fields: dict = {"engine": engine}
        for field_name, widget in self._inputs[engine].items():
            rule = PARSE_ENGINE_FIELDS[engine][field_name]
            if rule.get("secret"):
                fields[field_name] = widget.text()
            elif isinstance(widget, QCheckBox):
                fields[field_name] = widget.isChecked()
            else:
                fields[field_name] = widget.text().strip()
        return fields

    def save(self) -> None:
        model_config.save_config("parse_engine", **self._collect())

    def _on_test(self) -> None:
        engine = self._engine()
        fields = self._collect()
        self.test_btn.setEnabled(False)
        self.result_label.setStyleSheet("color:#555;")
        self.result_label.setText("测试中…")
        try:
            if engine == "deepseek":
                from ocr_agent.parsing.cloud.deepseek_ocr import (
                    DeepSeekOcrClient, resolve_deepseek_key)

                client = DeepSeekOcrClient(
                    api_base=fields["api_base"] or None,
                    model_id=fields["model_id"] or None)
                key = resolve_deepseek_key()
                if not key:
                    self.result_label.setStyleSheet("color:#8a1f1f;")
                    self.result_label.setText(
                        "API Key 未配置（保存表单或使用凭据管理器）")
                    return
                # 轻量探测：GET /v1/models 核对连通性与 Key（不产生识别费用）
                import httpx

                resp = httpx.get(f"{client.api_base.rstrip('/')}/models",
                                 headers={"Authorization": f"Bearer {key}"},
                                 timeout=15)
                if resp.status_code in (401, 403):
                    self.result_label.setStyleSheet("color:#8a1f1f;")
                    self.result_label.setText("认证失败（401/403）：API Key 无效")
                elif resp.status_code < 400:
                    self.result_label.setStyleSheet("color:#2e8b57;")
                    self.result_label.setText(
                        f"连接成功（服务 {client.api_base}，模型 {client.model_id}）。"
                        "完整识别在解析时进行并逐次授权。")
                else:
                    self.result_label.setStyleSheet("color:#8a1f1f;")
                    self.result_label.setText(f"服务错误（HTTP {resp.status_code}）")
            elif engine == "mineru":
                import httpx

                base = (fields["api_base"]
                        or "https://mineru.net/api/v4").rstrip("/")
                resp = httpx.get(base, timeout=15)
                # MinerU 无轻量探活端点：可达即视为网络通；Token 有效性在
                # 首次解析任务中验证（如实说明，不虚构能力）
                if resp.status_code < 500:
                    self.result_label.setStyleSheet("color:#2e8b57;")
                    msg = "服务可达。"
                    if (not fields["token"]
                            and not model_config.parse_engine_field("mineru",
                                                                    "token")):
                        msg += "尚未配置 API Token（首次解析前必须填写）。"
                    self.result_label.setText(msg)
                else:
                    self.result_label.setStyleSheet("color:#8a1f1f;")
                    self.result_label.setText(f"服务错误（HTTP {resp.status_code}）")
            else:  # local_paddle
                from ocr_agent.parsing import ocr_engine as _ocr

                cfg = _ocr.load_ocr_config()
                available = _ocr.resolve_available(cfg)
                if available == "paddleocr":
                    self.result_label.setStyleSheet("color:#2e8b57;")
                    self.result_label.setText(
                        "本地 PaddleOCR 环境可用（外部脚本方案，离线识别）。")
                else:
                    self.result_label.setStyleSheet("color:#8a1f1f;")
                    self.result_label.setText(
                        "本地 OCR 环境不可用：请核对 Paddle Python 解释器与 OCR 脚本"
                        "路径；扫描件可改用云端 OCR（需授权）。")
        except Exception as exc:  # noqa: BLE001 — 测试失败如实显示
            self.result_label.setStyleSheet("color:#8a1f1f;")
            self.result_label.setText(f"测试失败：{type(exc).__name__}: {exc}")
        finally:
            self.test_btn.setEnabled(True)


class ModelSettingsDialog(QDialog):
    """配置中心：文档识别与解析 + 智能理解模型（两类别，动态字段）。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("配置中心")
        self.setMinimumWidth(660)
        layout = QVBoxLayout(self)

        note = QLabel(
            "「文档识别与解析」按引擎配置（DeepSeek-OCR / MinerU / 本地 PaddleOCR）；"
            "「智能理解模型」供合同分析与智能问答共用，可使用本机/远程 Ollama 或云端接口。"
            "配置保存在本机数据目录；密钥存入 Windows 凭据管理器，不落明文文件。")
        note.setWordWrap(True)
        note.setStyleSheet("color:#555;")
        layout.addWidget(note)

        self.tabs = QTabWidget()
        self.parse_tab = _ParseEngineTab()
        self.llm_tab = _LlmTab()
        self.llm_tab.load_current(model_config.load_config().get("llm"))
        self.tabs.addTab(self.parse_tab, "文档识别与解析")
        self.tabs.addTab(self.llm_tab, "智能理解模型")
        layout.addWidget(self.tabs, 1)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        close_btn = QPushButton("关闭")
        self.save_btn = QPushButton("保存配置")
        self.save_btn.setDefault(True)
        buttons.addWidget(close_btn)
        buttons.addWidget(self.save_btn)
        layout.addLayout(buttons)

        close_btn.clicked.connect(self.reject)
        self.save_btn.clicked.connect(self._on_save)

    def _on_save(self) -> None:
        llm_tab = self.llm_tab
        if (llm_tab.current_kind() == "cloud"
                and (llm_tab.test_result or {}).get("tools") is False):
            answer = QMessageBox.question(
                self, "智能理解模型缺少工具调用能力",
                "所选模型未通过工具调用探测，保存后 Agent 无法正常选择工具。\n"
                "仍要保存吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                return
        try:
            self.parse_tab.save()
            self.llm_tab.save()
        except ModelConfigError as exc:
            QMessageBox.warning(self, "保存失败", exc.message)
            return
        QMessageBox.information(
            self, "已保存",
            "配置已保存并立即生效（后续任务使用新配置）。\n"
            "密钥已存入凭据存储，不落明文文件。")
        self.accept()
