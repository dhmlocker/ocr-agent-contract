"""OCR 引擎执行层（阶段 2 · T2）：Tesseract CLI 与 PaddleOCR 子进程复用。

设计要点：
- 新项目不直接依赖旧项目业务架构：PaddleOCR 通过**独立子进程**调用
  week2 `.venv-paddle` 的解释器运行 `scripts/paddle_ocr_subprocess.py`，
  结果经 JSON 文件回传；子进程有超时、错误处理与退出清理。
- 旧环境路径**全部可配置**（环境变量），不是永久写死的依赖：
    OCR_AGENT_OCR_ENGINE      auto | paddle | tesseract | none（默认 auto）
    OCR_AGENT_PADDLE_PYTHON   week2 venv 解释器路径（默认为已核实的现有环境）
    OCR_AGENT_PADDLE_SCRIPT   子进程脚本路径（默认本仓库 scripts/）
    OCR_AGENT_PADDLE_CACHE    模型缓存目录（默认 <仓库>/data/paddle_models，D 盘）
    OCR_AGENT_TESSERACT_CMD   tesseract 可执行文件（默认系统安装路径或 PATH）
    OCR_AGENT_OCR_TIMEOUT_S   子进程超时（默认 600，首次运行含模型下载）
- 所有调用只读旧环境（PYTHONDONTWRITEBYTECODE=1，工作目录不指向旧项目），
  不修改、不清 理、不写入旧目录。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

REPO_ROOT = Path(__file__).resolve().parents[3]
PADDLE_SUBPROCESS_SCRIPT = REPO_ROOT / "scripts" / "paddle_ocr_subprocess.py"
DEFAULT_PADDLE_PYTHON = Path(r"D:\Internship\week-two-ocr\ocr_code\.venv-paddle\Scripts\python.exe")
DEFAULT_TESSERACT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")

TESSERACT_LANGS = "chi_sim+eng"
TESSERACT_PSM = "6"  # 统一文本块（旧项目实测经验：中文整页更稳）


class OcrError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass
class OcrConfig:
    engine: str                      # auto | paddle | tesseract | none
    paddle_python: Path | None
    paddle_script: Path
    paddle_cache: Path
    tesseract_cmd: Path | None
    timeout_s: int


@dataclass
class OcrLine:
    text: str
    score: float
    poly: list[list[float]] = field(default_factory=list)  # 图像像素坐标 4 点


@dataclass
class OcrPageResult:
    page_index: int
    status: str                      # ok | failed
    width: int
    height: int
    lines: list[OcrLine]
    infer_seconds: float | None = None
    error: str | None = None


@dataclass
class OcrRunResult:
    engine: str                      # "paddleocr" | "tesseract"
    engine_version: str
    pages: list[OcrPageResult]
    init_seconds: float | None = None
    memory_peak_bytes: int | None = None
    raw: dict = field(default_factory=dict)  # 引擎原始 JSON（入 ocr_raw.json）


def load_ocr_config() -> OcrConfig:
    engine = os.environ.get("OCR_AGENT_OCR_ENGINE", "auto").strip().lower() or "auto"
    # 任务包 8：模型配置中心的本地 PaddleOCR 路径优先（外部脚本方案）
    from ocr_agent import model_config

    paddle_python_cfg = model_config.parse_engine_field("local_paddle",
                                                        "paddle_python")
    paddle_script_cfg = model_config.parse_engine_field("local_paddle",
                                                        "paddle_script")
    paddle_python = Path(paddle_python_cfg or os.environ.get(
        "OCR_AGENT_PADDLE_PYTHON", str(DEFAULT_PADDLE_PYTHON)))
    paddle_script = Path(paddle_script_cfg or os.environ.get(
        "OCR_AGENT_PADDLE_SCRIPT", str(PADDLE_SUBPROCESS_SCRIPT)))
    paddle_cache = Path(os.environ.get(
        "OCR_AGENT_PADDLE_CACHE", str(REPO_ROOT / "data" / "paddle_models")))
    tesseract_cmd = os.environ.get("OCR_AGENT_TESSERACT_CMD", str(DEFAULT_TESSERACT))
    if not Path(tesseract_cmd).is_file():
        which = shutil.which("tesseract")
        tesseract_cmd = which if which else tesseract_cmd
    try:
        timeout_s = int(os.environ.get("OCR_AGENT_OCR_TIMEOUT_S", "600"))
    except ValueError:
        timeout_s = 600
    return OcrConfig(
        engine=engine,
        paddle_python=paddle_python if paddle_python.is_file() else None,
        paddle_script=paddle_script if paddle_script.is_file() else None,
        paddle_cache=paddle_cache,
        tesseract_cmd=Path(tesseract_cmd) if Path(tesseract_cmd).is_file() else None,
        timeout_s=timeout_s,
    )


def resolve_available(cfg: OcrConfig) -> str | None:
    """按配置解析当前实际可用的引擎；不可用返回 None（不伪装成功）。"""
    if cfg.engine == "none":
        return None
    if cfg.engine == "paddle":
        return "paddleocr" if cfg.paddle_python and cfg.paddle_script else None
    if cfg.engine == "tesseract":
        return "tesseract" if cfg.tesseract_cmd else None
    # auto：优先 PaddleOCR（中文质量更好），其次 Tesseract
    if cfg.paddle_python and cfg.paddle_script:
        return "paddleocr"
    if cfg.tesseract_cmd:
        return "tesseract"
    return None


def extract_page_image(pdf_path: Path, page_index: int, out_dir: Path,
                       *, render_dpi: float | None = None) -> dict:
    """提取/渲染一页图像。

    - ``render_dpi=None``（本地 OCR 默认）：优先取嵌入图像，避免二次重采样；
    - ``render_dpi`` 给定时**始终按该 DPI 渲染显示页**（旋转、裁剪已应用）：
      送云端识别的图像与阅读器显示空间同向同比例，云端坐标才能被核实并
      复用为页面坐标（任务包2 · T2-03；嵌入图像可能是旋转放置的，直接
      上传会导致坐标整体错位）。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(str(pdf_path)) as doc:
        page = doc[page_index]
        if render_dpi is None:
            images = page.get_images(full=True)
            if images:
                xref = images[0][0]
                info = doc.extract_image(xref)
                path = out_dir / f"page_{page_index:04d}.{info['ext']}"
                path.write_bytes(info["image"])
                return {"path": str(path), "page_index": page_index,
                        "width": info["width"], "height": info["height"],
                        "render_dpi": None}
        # 无嵌入图像（矢量“扫描页”兜底）或要求坐标一致：按 DPI 渲染显示页
        dpi = max(72, int(round(float(render_dpi)))) if render_dpi else 200
        pix = page.get_pixmap(dpi=dpi)
        path = out_dir / f"page_{page_index:04d}.png"
        pix.save(str(path))
        return {"path": str(path), "page_index": page_index,
                "width": pix.width, "height": pix.height, "render_dpi": dpi}


def normalize_poly(poly: list[list[float]], width: int, height: int) -> tuple | None:
    """4 点多边形 → 轴对齐 0–1 bbox；无法可靠转换时返回 None。

    先按图像像素边界裁剪，再除以宽高；绝不允许产生越界或零宽的假坐标。
    """
    if not poly or width <= 0 or height <= 0:
        return None
    try:
        xs = [float(p[0]) for p in poly]
        ys = [float(p[1]) for p in poly]
    except (TypeError, ValueError, IndexError):
        return None
    x0 = max(0.0, min(xs)) / width
    x1 = min(float(width), max(xs)) / width
    y0 = max(0.0, min(ys)) / height
    y1 = min(float(height), max(ys)) / height
    if not (0.0 <= x0 <= 1.0 and 0.0 <= x1 <= 1.0 and 0.0 <= y0 <= 1.0 and 0.0 <= y1 <= 1.0):
        return None
    if not (x0 < x1 and y0 < y1):
        return None
    return (x0, y0, x1, y1)


def run_ocr(images: list[dict], cfg: OcrConfig, engine: str) -> OcrRunResult:
    if engine == "paddleocr":
        return _run_paddle(images, cfg)
    if engine == "tesseract":
        return _run_tesseract(images, cfg)
    raise OcrError("ENGINE_UNSUPPORTED", f"未知 OCR 引擎: {engine}")


# ---------------------------------------------------------------------------
# PaddleOCR（子进程复用 week2 venv）


def _paddle_env(cfg: OcrConfig) -> dict:
    env = dict(os.environ)
    env["PADDLE_PDX_CACHE_HOME"] = str(cfg.paddle_cache)   # 模型缓存 → D 盘
    env["PADDLE_HOME"] = str(cfg.paddle_cache)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _peak_ws_poller(pid: int):
    """轮询子进程峰值工作集（Windows）；非 Windows 或句柄不可用返回 None。"""
    if os.name != "nt" or pid <= 0:
        return None
    import ctypes
    import ctypes.wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.wintypes.DWORD),
            ("PageFaultCount", ctypes.wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    peak = [0]
    stop = threading.Event()

    def poll() -> None:
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(ProcessMemoryCounters)
        while not stop.wait(0.15):
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters),
                                          counters.cb):
                peak[0] = max(peak[0], counters.WorkingSetSize)

    thread = threading.Thread(target=poll, name="ocr-mem-poll", daemon=True)
    thread.start()

    def finish() -> int:
        stop.set()
        thread.join(timeout=1.0)
        kernel32.CloseHandle(handle)
        return peak[0]

    return finish


def _run_paddle(images: list[dict], cfg: OcrConfig) -> OcrRunResult:
    if not images:
        return OcrRunResult(engine="paddleocr", engine_version="unavailable",
                            pages=[], raw={"skipped": "no images"})
    memory_peak = None
    with tempfile.TemporaryDirectory(prefix="ocr_paddle_") as tmp:
        tmp_dir = Path(tmp)
        job_path = tmp_dir / "job.json"
        out_path = tmp_dir / "result.json"
        job_path.write_text(json.dumps({"images": images}, ensure_ascii=False),
                            encoding="utf-8")
        finish_poll = None
        try:
            proc = subprocess.Popen(
                [str(cfg.paddle_python), "-B", str(cfg.paddle_script),
                 "--job", str(job_path), "--out", str(out_path)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace",
                env=_paddle_env(cfg), cwd=str(REPO_ROOT),
            )  # 工作目录绝不指向旧项目
            finish_poll = _peak_ws_poller(proc.pid)
        except OSError as exc:
            raise OcrError("OCR_START_FAILED",
                           f"PaddleOCR 子进程启动失败: {exc}") from exc
        try:
            stdout, stderr = proc.communicate(timeout=cfg.timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate(timeout=10)
            raise OcrError("OCR_TIMEOUT",
                           f"PaddleOCR 子进程超时（>{cfg.timeout_s}s）")
        finally:
            if finish_poll is not None:
                memory_peak = finish_poll()
        if proc.returncode != 0:
            raise OcrError(
                "OCR_SUBPROCESS_FAILED",
                f"PaddleOCR 子进程退出码 {proc.returncode}；"
                f"stderr 末尾: {stderr[-400:] if stderr else '空'}",
            )
        if not out_path.is_file():
            raise OcrError("OCR_NO_RESULT", "子进程未产出结果文件")
        payload = json.loads(out_path.read_text(encoding="utf-8"))

    pages: list[OcrPageResult] = []
    for item in payload.get("pages", []):
        lines = [
            OcrLine(text=line["text"], score=line.get("score", 0.0),
                    poly=line.get("poly", []))
            for line in item.get("lines", [])
        ]
        pages.append(OcrPageResult(
            page_index=item["page_index"], status=item.get("status", "failed"),
            width=item.get("width", 0), height=item.get("height", 0),
            lines=lines, infer_seconds=item.get("infer_seconds"),
            error=item.get("error"),
        ))
    engine_version = (f"paddleocr-{payload.get('paddleocr_version', '?')}"
                      f"/paddle-{payload.get('paddle_version', '?')}")
    return OcrRunResult(engine="paddleocr", engine_version=engine_version,
                        pages=pages, init_seconds=payload.get("init_seconds"),
                        memory_peak_bytes=memory_peak, raw=payload)


# ---------------------------------------------------------------------------
# Tesseract（系统安装，直接 CLI + TSV 行级坐标）


def _run_tesseract(images: list[dict], cfg: OcrConfig) -> OcrRunResult:
    pages: list[OcrPageResult] = []
    memory_peaks: list[int] = []
    for item in images:
        finish_poll = None
        try:
            proc = subprocess.Popen(
                [str(cfg.tesseract_cmd), item["path"], "stdout",
                 "-l", TESSERACT_LANGS, "--psm", TESSERACT_PSM, "tsv"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace",
            )
            finish_poll = _peak_ws_poller(proc.pid)
        except OSError as exc:
            pages.append(OcrPageResult(page_index=item["page_index"], status="failed",
                                       width=item["width"], height=item["height"],
                                       lines=[], error=f"tesseract 启动失败: {exc}"))
            continue
        try:
            stdout, stderr = proc.communicate(timeout=cfg.timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate(timeout=10)
            pages.append(OcrPageResult(page_index=item["page_index"], status="failed",
                                       width=item["width"], height=item["height"],
                                       lines=[], error="OCR 超时"))
            continue
        finally:
            if finish_poll is not None:
                memory_peaks.append(finish_poll())
        if proc.returncode != 0:
            pages.append(OcrPageResult(page_index=item["page_index"], status="failed",
                                       width=item["width"], height=item["height"],
                                       lines=[],
                                       error=f"退出码 {proc.returncode}: "
                                             f"{(stderr or '')[-200:]}"))
            continue
        lines = _parse_tesseract_tsv(stdout, item["width"], item["height"])
        pages.append(OcrPageResult(page_index=item["page_index"], status="ok",
                                   width=item["width"], height=item["height"],
                                   lines=lines))
    memory_peak = max(memory_peaks) if memory_peaks else None
    return OcrRunResult(engine="tesseract", engine_version=_tesseract_version(cfg),
                        pages=pages, memory_peak_bytes=memory_peak, raw={})


def _tesseract_version(cfg: OcrConfig) -> str:
    if not cfg.tesseract_cmd:
        return "unavailable"
    try:
        completed = subprocess.run(
            [str(cfg.tesseract_cmd), "--version"], capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=30,
        )
        first = (completed.stdout or completed.stderr or "").strip().splitlines()
        return first[0].strip() if first else "tesseract"
    except Exception:
        return "tesseract"


def _parse_tesseract_tsv(tsv: str, width: int, height: int) -> list[OcrLine]:
    """解析 TSV（词级）并按 (block, par, line) 聚合成行；行 bbox 为词框并集。"""
    header: list[str] | None = None
    grouped: dict[tuple, list[dict]] = {}
    for raw_line in tsv.splitlines():
        parts = raw_line.split("\t")
        if header is None:
            header = parts
            continue
        if len(parts) != len(header):
            continue
        row = dict(zip(header, parts))
        if row.get("level") != "5":  # 仅词级
            continue
        text = row.get("text", "").strip()
        if not text or float(row.get("conf", "-1")) < 0:
            continue
        key = (row.get("block_num"), row.get("par_num"), row.get("line_num"))
        grouped.setdefault(key, []).append({
            "text": text,
            "left": int(row["left"]), "top": int(row["top"]),
            "width": int(row["width"]), "height": int(row["height"]),
            "conf": float(row["conf"]),
        })
    lines: list[OcrLine] = []
    for key in sorted(grouped, key=lambda k: (int(k[0] or 0), int(k[1] or 0), int(k[2] or 0))):
        words = grouped[key]
        text = " ".join(w["text"] for w in words).strip()
        if not text:
            continue
        x0 = min(w["left"] for w in words)
        y0 = min(w["top"] for w in words)
        x1 = max(w["left"] + w["width"] for w in words)
        y1 = max(w["top"] + w["height"] for w in words)
        poly = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        score = sum(w["conf"] for w in words) / len(words) / 100.0
        lines.append(OcrLine(text=text, score=score, poly=poly))
    # 行级 bbox 归一化由 normalize_poly 统一处理
    lines = [_renorm_line(line, width, height) for line in lines]
    return [line for line in lines if line is not None]


def _renorm_line(line: OcrLine, width: int, height: int) -> OcrLine | None:
    if width <= 0 or height <= 0:
        return None
    xs = [p[0] for p in line.poly] or [0]
    ys = [p[1] for p in line.poly] or [0]
    x0, x1 = max(0.0, min(xs)) / width, min(float(width), max(xs)) / width
    y0, y1 = max(0.0, min(ys)) / height, min(float(height), max(ys)) / height
    if not (x0 < x1 and y0 < y1):
        return None
    line.poly = [[x0 * width, y0 * height], [x1 * width, y0 * height],
                 [x1 * width, y1 * height], [x0 * width, y1 * height]]
    return line
