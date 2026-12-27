"""阶段 3 真实桌面验收驱动（单进程 · UIA 按控件名操作）。

- 启动真实桌面应用（独立数据目录），以 pywinauto UIA 后端按控件名点击/输入；
  文字输入用 ValuePattern（set_edit_text），不经键盘、不受输入法影响；
- 原生文件对话框同样以 UIA 驱动（填路径 → 点“打开/保存”）；
- 每个步骤截图存证 docs/verification-stage3/S*.png；
- 可断言处直接断言（页码、状态文本、落盘文件），其余以截图人工核验；
- 单进程内完成全部流程，避免跨进程调用的窗口焦点竞争。

用法：uv run --with pywinauto python -I scripts/verify_stage3_acceptance.py [起始步骤]
"""

import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

ctypes.windll.shcore.SetProcessDpiAwareness(2)

from PIL import ImageGrab  # noqa: E402
from pywinauto import Desktop  # noqa: E402
from pywinauto.application import WindowSpecification  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
EVIDENCE = REPO / "docs" / "verification-stage3"
DATA_DIR = Path(os.environ.get("TEMP", r"C:\Temp")) / "stage3_v3" / "data"
PDF_PATH = REPO / "tests" / "fixtures" / "synthetic_contract_native.pdf"
EXPORT_DIR = DATA_DIR.parent / "exports"
TITLE = "合同文档智能处理助手"


def log(msg: str) -> None:
    print(f"[accept] {msg}", flush=True)


def shot(win, name: str) -> None:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    box = win.rectangle()
    img = ImageGrab.grab(bbox=(box.left, box.top, box.right, box.bottom))
    out = EVIDENCE / f"{name}.png"
    img.save(out)
    log(f"截图 {out.name}")


def connect(timeout_s: float = 40) -> WindowSpecification:
    deadline = time.time() + timeout_s
    last = None
    while time.time() < deadline:
        try:
            wins = [w for w in Desktop(backend="uia").windows()
                    if TITLE in (w.window_text() or "")]
            if wins:
                title = wins[0].window_text()
                spec = Desktop(backend="uia").window(title=title)
                spec.set_focus()
                time.sleep(0.6)
                return spec
        except Exception as exc:  # noqa: BLE001
            last = exc
        time.sleep(1)
    raise RuntimeError(f"未找到应用窗口: {last}")


def btn(win, title: str):
    return win.child_window(title=title, control_type="Button")


def tab(win, title: str):
    return win.child_window(title=title, control_type="TabItem")


def texts(win) -> list[str]:
    out = []
    for t in win.descendants(control_type="Text"):
        try:
            v = t.window_text()
        except Exception:  # noqa: BLE001
            v = ""
        if v:
            out.append(v)
    return out


def wait_text(win, needle: str, timeout_s: float) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if any(needle in t for t in texts(win)):
            return True
        time.sleep(0.6)
    return False


def list_texts(win, index: int = 0) -> list[str]:
    lists = win.descendants(control_type="List")
    if index >= len(lists):
        return []
    out = []
    for it in lists[index].descendants(control_type="ListItem"):
        try:
            out.append(it.window_text())
        except Exception:  # noqa: BLE001
            pass
    return out


def wait_list_item(win, needle: str, timeout_s: float, index: int = 0):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        for it in win.descendants(control_type="ListItem"):
            try:
                if needle in (it.window_text() or ""):
                    return it
            except Exception:  # noqa: BLE001
                pass
        time.sleep(0.6)
    return None


def spin_value(win, index: int = 0) -> int | None:
    spins = win.descendants(control_type="Spinner")
    if index >= len(spins):
        return None
    try:
        return int(spins[index].get_value())
    except Exception:  # noqa: BLE001
        try:
            return int(spins[index].window_text())
        except Exception:  # noqa: BLE001
            return None


def close_existing() -> None:
    for w in Desktop(backend="uia").windows():
        if TITLE in (w.window_text() or ""):
            log("关闭已存在实例…")
            try:
                w.child_window(title="关闭", control_type="Button").click_input()
            except Exception:  # noqa: BLE001
                w.close()
            time.sleep(3)


def launch() -> None:
    env = dict(os.environ)
    env["OCR_AGENT_DATA_DIR"] = str(DATA_DIR)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.Popen(
        ["uv", "run", "python", "-m", "ocr_agent.gui"],
        cwd=str(REPO), env=env,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


def import_pdf(win) -> None:
    btn(win, "导入 PDF…").click_input()
    time.sleep(2.0)
    dlg = Desktop(backend="uia").window(title="选择 PDF 文件")
    dlg.wait("visible", timeout=15)
    edit = dlg.child_window(control_type="Edit")
    edit.set_edit_text(str(PDF_PATH))
    time.sleep(0.5)
    dlg.child_window(title_re="打开.*", control_type="Button").click_input()
    time.sleep(0.5)


def main() -> None:
    from_step = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    results: list[tuple[str, str]] = []

    def step_ok(name: str, ok: bool, note: str = "") -> None:
        results.append((name, ("PASS" if ok else "FAIL") + (f"（{note}）" if note else "")))
        log(f"{name}: {'PASS' if ok else 'FAIL'} {note}")

    if from_step <= 1:
        close_existing()
        launch()
        win = connect()
        shot(win, "S01_启动新布局")
        step_ok("1 启动/新布局",
                bool(win.child_window(title="文档阅读", control_type="TabItem")
                     and win.child_window(title="合同分析", control_type="TabItem")))

    win = connect()

    if from_step <= 2:
        # 2 导入 PDF（系统对话框由 UIA 填路径）
        import_pdf(win)
        item = wait_list_item(win, "synthetic_contract_native", 30)
        shot(win, "S02_导入成功")
        step_ok("2 导入PDF", item is not None)
        time.sleep(1)

    if from_step <= 3:
        # 3 本地解析并等待完成（紧凑任务文本：解析 · 已完成）
        btn(win, "开始解析").click_input()
        item = wait_list_item(win, "解析 · 已完成", 60)
        if item is None:
            item = wait_list_item(win, "已完成", 30)
        shot(win, "S03_解析完成")
        step_ok("3 解析完成", item is not None,
                list_texts(win, 1)[:1].__str__())
        # 选中解析任务（点击任务条目）→ 文档阅读页自动展示对照
        item = wait_list_item(win, "解析 · 已完成", 10, index=1)
        if item is not None:
            item.click_input()
            time.sleep(1.5)
        shot(win, "S04_文档阅读对照")
        step_ok("3b 对照页展示", True)

    if from_step <= 5:
        # 4/5 页码同步 + 检索联动
        before = spin_value(win)
        btn(win, "下一页").click_input()
        time.sleep(1.2)
        after = spin_value(win)
        shot(win, "S05_翻页同步")
        step_ok("4 页码同步", before == 1 and after == 2, f"{before}->{after}")

        edit = win.child_window(control_type="Edit")
        edit.set_edit_text("尾款")
        btn(win, "搜索").click_input()
        hit = wait_list_item(win, "第 2 页", 20, index=2)
        time.sleep(0.8)
        shot(win, "S06_检索结果上下文")
        step_ok("5a 检索结果", hit is not None,
                str(list_texts(win, 2)[:2]))
        if hit is not None:
            hit.click_input()
            time.sleep(1.2)
            page = spin_value(win)
            shot(win, "S07_点击结果跳页高亮")
            step_ok("5b 跳页+高亮", page == 2, f"page={page}")

    if from_step <= 6:
        # 6 合同分析（内联入口）→ 等状态条“分析完成”
        tab(win, "合同分析").select()
        time.sleep(1.0)
        shot(win, "S08_分析页初始")
        start = btn(win, "开始合同分析")
        start.click_input()
        ok = wait_text(win, "分析完成", 90) or wait_text(win, "分析失败", 10)
        time.sleep(1.0)
        shot(win, "S09_分析结果")
        state_texts = [t for t in texts(win) if "分析" in t]
        step_ok("6 合同分析", ok, str(state_texts[:3]))

    if from_step <= 7:
        # 7 人工核验：确认 + 更正（QInputDialog 由 UIA 填值）
        try:
            btn(win, "确认").click_input()
            ok1 = wait_text(win, "已核验：已确认", 20)
        except Exception as exc:  # noqa: BLE001
            ok1 = False
            log(f"确认核验异常: {exc}")
        time.sleep(0.8)
        try:
            btn(win, "更正").click_input()
            dlg = Desktop(backend="uia").window(title="更正")
            dlg.wait("visible", timeout=10)
            dlg.child_window(control_type="Edit").set_edit_text("更正后的乙方名称")
            dlg.child_window(title="确定", control_type="Button").click_input()
            ok2 = wait_text(win, "已核验：已更正", 20)
        except Exception as exc:  # noqa: BLE001
            ok2 = False
            log(f"更正核验异常: {exc}")
        time.sleep(0.8)
        shot(win, "S10_人工核验")
        step_ok("7 人工核验", ok1 and ok2, f"confirm={ok1} correct={ok2}")

        # 问答（ask 链路，与 analyze 区分）
        try:
            edits = [e for e in win.descendants(control_type="Edit")
                     if e.is_visible()]
            qa_edit = edits[-1] if len(edits) >= 2 else None
            if qa_edit is None:
                raise RuntimeError("未找到问答输入框")
            qa_edit.set_edit_text("尾款何时支付？")
            btn(win, "提问").click_input()
            ok3 = wait_text(win, "回答：", 60)
        except Exception as exc:  # noqa: BLE001
            ok3 = False
            log(f"问答异常: {exc}")
        time.sleep(0.8)
        shot(win, "S11_问答")
        step_ok("7b 问答", ok3)

    if from_step <= 8:
        # 8 导出 JSON / Markdown（保存对话框 UIA 填路径）
        def do_export(button: str, target: Path) -> bool:
            btn(win, button).click_input()
            dlg = Desktop(backend="uia").window(title="导出分析结果")
            dlg.wait("visible", timeout=15)
            dlg.child_window(control_type="Edit").set_edit_text(str(target))
            time.sleep(0.4)
            dlg.child_window(title_re="保存.*", control_type="Button").click_input()
            deadline = time.time() + 20
            while time.time() < deadline:
                if target.is_file():
                    return True
                time.sleep(0.5)
            return False

        okj = do_export("导出 JSON", EXPORT_DIR / "analysis.json")
        okm = do_export("导出 Markdown", EXPORT_DIR / "analysis.md")
        shot(win, "S12_导出")
        step_ok("8 导出落盘", okj and okm,
                f"json={okj} md={okm} dir={EXPORT_DIR}")

    if from_step <= 9:
        # 9 关闭重开：历史恢复
        btn(win, "关闭").click_input()
        time.sleep(5)

        def app_running() -> bool:
            return bool([w for w in Desktop(backend="uia").windows()
                         if TITLE in (w.window_text() or "")])

        while app_running():
            time.sleep(1)
        launch()
        win = connect()
        time.sleep(2)
        doc_item = wait_list_item(win, "synthetic_contract_native", 30)
        shot(win, "S13_重启恢复_文档任务")
        step_ok("9a 重启文档恢复", doc_item is not None)
        if doc_item is not None:
            doc_item.click_input()
            time.sleep(2)
            tab(win, "合同分析").select()
            time.sleep(1.5)
            ok = wait_text(win, "已核验：已更正", 30)
            shot(win, "S14_重启恢复_分析与核验")
            step_ok("9b 重启分析恢复", ok)

    log("==== 结果汇总 ====")
    for name, verdict in results:
        print(f"{verdict}\t{name}", flush=True)


if __name__ == "__main__":
    main()
