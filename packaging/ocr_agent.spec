# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 构建配置（任务包 7 T7-02）：多文件便携部署（onedir）。

- 单目录便于升级与排错，不追求单 EXE；
- 数据/配置目录在 %LOCALAPPDATA%/ocr-agent-contract，与程序目录分离；
- 本地 OCR（PaddleOCR）为外部脚本方案，不打入包内：打包版默认无本地 OCR
  （扫描页标记 ocr_pending），云端 OCR 可用（需逐次授权），详见使用说明。
"""
from PyInstaller.utils.hooks import collect_submodules

hiddenimports = (
    collect_submodules("ocr_agent")
    + collect_submodules("uvicorn")
    + collect_submodules("anyio")
    + [
        "uvicorn.protocols.http.auto",
        "uvicorn.protocols.websockets.auto",
        "uvicorn.loops.auto",
        "uvicorn.lifespan.on",
        "langgraph",
        "langgraph.graph",
        "langchain_core",
        "pydantic",
        "pydantic_settings",
        "pymupdf",
        "pypdfium2",
        "httpx",
        "fastapi",
    ]
)

a = Analysis(
    ["ocr_agent_launcher.py"],
    pathex=["../src"],
    binaries=[],
    datas=[],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter", "matplotlib", "IPython", "jupyter", "pytest",
        "paddle", "paddleocr", "torch", "transformers", "PyQt5", "PyQt6",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="OCR_Agent",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,          # 桌面程序：不弹控制台（子进程各自重定向到日志）
    disable_windowed_traceback=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="OCR_Agent",
)
