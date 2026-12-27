"""GUI 包：PySide6 桌面工作台（阶段 1）。

界面不直接执行耗时任务：API 与 Worker 由 QProcess 独立启动，
界面通过本机 HTTP + 轮询获取状态。
"""
