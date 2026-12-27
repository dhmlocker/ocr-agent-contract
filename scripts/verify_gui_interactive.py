"""真实桌面窗口操作驱动（阶段 3 验收）：OS 级鼠标/键盘操作真实运行的桌面应用。

用法（在仓库根目录）：
  uv run --with pyautogui,pyperclip python -I scripts/verify_gui_interactive.py <action> [...]

动作：
  rect                打印应用窗口物理矩形 (left,top,width,height)
  activate            将应用窗口带到前台（点击标题栏）
  shot NAME           截取应用窗口区域保存到 docs/verification-stage3/NAME.png
  click FX FY         按窗口内比例坐标 (0-1) 左键单击
  dblclick FX FY      按窗口内比例坐标双击
  clickpx X Y         按屏幕绝对物理像素单击
  move FX FY          仅移动鼠标（不点击）
  type TEXT           剪贴板粘贴输入（支持中文）
  typetype TEXT       逐键输入（仅 ASCII，用于系统文件对话框）
  key NAME            按键：enter/esc/tab/down/...
  scroll FX FY DELTA  在窗口内比例坐标处滚动
  wait SECONDS        等待

说明：本脚本只对"用户真实可见的窗口"注入操作系统级输入事件并截图存证，
不使用 QTest/offscreen/Mock；截图作为人工核验证据保存。
"""

import ctypes
import sys
import time
from pathlib import Path

ctypes.windll.shcore.SetProcessDpiAwareness(2)  # 物理像素坐标

import pyautogui  # noqa: E402
import pygetwindow as pgw  # noqa: E402
import pyperclip  # noqa: E402

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0.25

TITLE_SUBSTR = "合同文档智能处理助手"
EVIDENCE = Path(__file__).resolve().parents[1] / "docs" / "verification-stage3"


def find_window():
    wins = [w for w in pgw.getAllWindows()
            if TITLE_SUBSTR in (w.title or "") and w.visible]
    if not wins:
        print("WINDOW-NOT-FOUND")
        sys.exit(2)
    return wins[0]


def clamp_pos(fx: float, fy: float) -> tuple[int, int]:
    box = find_window().box
    x = int(box.left + float(fx) * box.width)
    y = int(box.top + float(fy) * box.height)
    return x, y


def main() -> None:
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(1)
    action = args[0]

    if action == "wait":
        time.sleep(float(args[1]))
        print("waited", args[1])
        return

    win = find_window()

    if action == "rect":
        b = win.box
        print(f"{b.left},{b.top},{b.width},{b.height}")
        return

    if action == "activate":
        win.activate()
        time.sleep(0.5)
        # SetForegroundWindow 偶发失效：补一次标题栏点击确保前台
        b = win.box
        pyautogui.click(b.left + int(b.width * 0.4), b.top + 12)
        time.sleep(0.4)
        print("activated", win.title)
        return

    if action == "shot":
        name = args[1]
        EVIDENCE.mkdir(parents=True, exist_ok=True)
        b = win.box
        img = pyautogui.screenshot(
            region=(b.left, b.top, b.width, b.height))
        out = EVIDENCE / f"{name}.png"
        img.save(out)
        print("saved", out)
        return

    if action == "click":
        x, y = clamp_pos(args[1], args[2])
        pyautogui.click(x, y)
        print("clicked", x, y)
        return

    if action == "dblclick":
        x, y = clamp_pos(args[1], args[2])
        pyautogui.doubleClick(x, y)
        print("dblclicked", x, y)
        return

    if action == "clickpx":
        pyautogui.click(int(args[1]), int(args[2]))
        print("clicked-px", args[1], args[2])
        return

    if action == "move":
        x, y = clamp_pos(args[1], args[2])
        pyautogui.moveTo(x, y)
        print("moved", x, y)
        return

    if action == "type":
        text = args[1]
        pyperclip.copy(text)
        pyautogui.hotkey("ctrl", "v")
        time.sleep(0.3)
        print("pasted", len(text), "chars")
        return

    if action == "pastefield":
        # 全选后粘贴：用于带预填内容的输入框（如保存对话框文件名）
        text = args[1]
        pyperclip.copy(text)
        pyautogui.hotkey("ctrl", "a")
        time.sleep(0.15)
        pyautogui.hotkey("ctrl", "v")
        time.sleep(0.3)
        print("select-all pasted", len(text), "chars")
        return

    if action == "typetype":
        pyautogui.typewrite(args[1], interval=0.02)
        print("typed", args[1])
        return

    if action == "key":
        pyautogui.press(args[1])
        print("pressed", args[1])
        return

    if action == "scroll":
        x, y = clamp_pos(args[1], args[2])
        pyautogui.scroll(int(args[3]), x=x, y=y)
        print("scrolled", args[3], "at", x, y)
        return

    print("UNKNOWN-ACTION", action)
    sys.exit(1)


if __name__ == "__main__":
    main()
