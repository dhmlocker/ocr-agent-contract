"""任务包 5 · 统一工作台离屏截图（布局 QA 用，多种窗口尺寸）。

流程与真实用户一致：导入 → 本地解析 → 规则分析 → Agent 问答（决策层脚本化，
零真实网络请求）。输出到 outputs/gui_shots/t5_ui/。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:\\Windows\\Fonts")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from conftest import NATIVE_PDF  # noqa: E402
from test_gui_offscreen import make_stack, wait_until  # noqa: E402


def main() -> int:
    out_dir = Path("outputs/gui_shots/t5_ui")
    out_dir.mkdir(parents=True, exist_ok=True)

    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    app = QApplication.instance() or QApplication([])

    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="t5ui-"))
    # mock 决策脚本路径必须在 Worker 启动前进入环境（Worker 执行时才读文件内容）
    script_file = out_dir / "_llm_script.json"
    script_file.write_text("[]", encoding="utf-8")
    os.environ["OCR_AGENT_LLM_MOCK_SCRIPT"] = str(script_file)

    manager, window = make_stack(tmp / "data")
    try:
        assert wait_until(
            lambda: window.api_ready_flag() and window.worker_ready_flag(), 40)
        window.import_pdf_path(NATIVE_PDF)
        assert wait_until(lambda: window.doc_list.count() == 1, 25)
        doc_id = window._documents[0]["id"]
        window.resize(1600, 900)
        QTest.qWait(300)

        # 空态（默认视图：合同分析）
        window.grab().save(str(out_dir / "1_default_empty_1600.png"))

        # 本地解析（真实；解析入口在识别文本视图顶部）
        window.right_tabs.setCurrentIndex(2)
        QTest.mouseClick(window.parse_btn, Qt.MouseButton.LeftButton)
        assert wait_until(
            lambda: any(t["status"] == "completed" for t in window._tasks), 60)
        # 等识别文本渲染
        assert wait_until(
            lambda: "第 1 页" in window.compare.ocr_view.toPlainText(), 15)
        window.right_tabs.setCurrentIndex(2)
        QTest.qWait(300)
        window.grab().save(str(out_dir / "2_parsed_1600.png"))

        # 规则分析（真实链路，零网络；分析入口在合同概览视图顶部）
        window._analysis_consent_hook = lambda info: "rule"
        QTest.mouseClick(window.analyze_btn, Qt.MouseButton.LeftButton)
        assert wait_until(
            lambda: "甲方" in window.analysis_view.toPlainText()
            or "分析范围" in window.analysis_view.toPlainText(), 60)
        window.right_tabs.setCurrentIndex(0)
        QTest.qWait(300)
        window.grab().save(str(out_dir / "3_analysis_1600.png"))

        # Agent 问答（脚本化）
        script_file.write_text(json.dumps([
            {"thought": "查付款条款", "tool": "get_clause_context",
             "params": {"document_id": doc_id, "focus": "尾款支付"}},
            {"thought": "提交", "final": {
                "answer": "尾款在验收合格后十个工作日内支付剩余70%；"
                          "总价款为人民币壹拾万元整（￥100,000.00）。",
                "confidence": "high",
                "evidence": [
                    {"page_number": 1,
                     "quote": "6.2 尾款：验收合格后十个工作日内，"
                              "甲方向乙方支付剩余70%的尾款。"},
                    {"page_number": 0,
                     "quote": "本合同总价款为人民币壹拾万元整"}],
                "stop_reason": "完成"}},
        ], ensure_ascii=False), encoding="utf-8")
        os.environ["OCR_AGENT_LLM_MOCK_SCRIPT"] = str(script_file)
        # 决策脚本在 Worker 子进程中读取：重新写脚本后运行 Agent
        window.right_tabs.setCurrentIndex(1)
        window._llm_consent_hook = lambda info: True
        window.agent_goal_input.setText("尾款什么时候支付？合同总价款是多少？")
        QTest.mouseClick(window.agent_run_btn, Qt.MouseButton.LeftButton)
        assert wait_until(
            lambda: "尾款" in window.agent_view.toPlainText()
            and "evidence-page:" in window.agent_view.toHtml(), 90)
        QTest.qWait(300)
        window.grab().save(str(out_dir / "4_qa_1600.png"))

        # 小窗口（1280x800）+ 收起导航 + 收起抽屉
        window._set_drawer_expanded(False)
        window.panel_toggle_btn.setChecked(False)
        window.resize(1280, 800)
        QTest.qWait(400)
        window.grab().save(str(out_dir / "5_compact_1280.png"))

        # 识别文本视图 + 展开抽屉
        window.panel_toggle_btn.setChecked(True)
        window._set_drawer_expanded(True)
        window.right_tabs.setCurrentIndex(2)
        window.resize(1600, 900)
        QTest.qWait(400)
        window.grab().save(str(out_dir / "6_ocr_view_1600.png"))
        # 展开的抽屉（默认收起状态对照）
        window.right_tabs.setCurrentIndex(0)
        QTest.qWait(300)
        window.grab().save(str(out_dir / "7_drawer_expanded_1600.png"))

        print("saved shots to", out_dir.resolve())
        return 0
    finally:
        window.close()
        QTest.qWait(300)
        if not manager.all_stopped():
            manager.stop()


if __name__ == "__main__":
    sys.exit(main())
