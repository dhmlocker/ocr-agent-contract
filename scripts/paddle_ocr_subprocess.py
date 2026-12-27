"""PaddleOCR 识别子进程（由 week2 `.venv-paddle` 的解释器执行，独立进程）。

新项目负责构造任务文件并调用本脚本；本脚本只依赖该 venv 内的
paddleocr/paddle/Pillow/numpy，不引用任何旧项目业务代码。
方向分类/文档矫正/文本行方向全部显式关闭：CPU 上更快，且避免下载额外模型。

输入：--job  JSON 文件：{"images": [{"path","page_index"}], }
输出：--out  JSON 文件：{"status","pages":[{"page_index","lines":[{"text","score","poly"}],...}]}
结束标记：stdout 打印 OCR_SUBPROCESS_DONE（父进程用于诊断）。
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import time


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    with open(args.job, encoding="utf-8") as fh:
        job = json.load(fh)
    images = job["images"]

    import numpy as np
    from PIL import Image

    init_start = time.perf_counter()
    from paddleocr import PaddleOCR

    ocr = PaddleOCR(
        use_doc_orientation_classify=False,   # 关闭文档方向分类（避免额外模型下载）
        use_doc_unwarping=False,              # 关闭文档矫正
        use_textline_orientation=False,       # 关闭文本行方向（避免 cls 模型）
        enable_mkldnn=False,                  # CPU 上更稳
        engine="paddle",
    )
    init_seconds = round(time.perf_counter() - init_start, 3)

    pages = []
    any_failed = False
    for item in images:
        page_index = item["page_index"]
        try:
            image = Image.open(item["path"]).convert("RGB")
            arr = np.asarray(image)[:, :, ::-1]  # RGB -> BGR
            infer_start = time.perf_counter()
            result = ocr.predict(arr)
            infer_seconds = round(time.perf_counter() - infer_start, 3)

            lines = []
            for res in result:
                data = res.json if hasattr(res, "json") else {}
                inner = data.get("res", data) if isinstance(data, dict) else {}
                texts = inner.get("rec_texts", []) or []
                scores = inner.get("rec_scores", []) or []
                polys = inner.get("rec_polys", []) or []
                for i, text in enumerate(texts):
                    text = str(text).strip()
                    if not text:
                        continue
                    poly = []
                    if i < len(polys):
                        try:
                            poly = [[float(x), float(y)] for x, y in polys[i]]
                        except (TypeError, ValueError):
                            poly = []
                    lines.append({
                        "text": text,
                        "score": float(scores[i]) if i < len(scores) else 0.0,
                        "poly": poly,
                    })
            pages.append({
                "page_index": page_index,
                "status": "ok",
                "width": image.width,
                "height": image.height,
                "lines": lines,
                "infer_seconds": infer_seconds,
            })
        except Exception as exc:  # 单页失败不影响其他页
            pages.append({
                "page_index": page_index,
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            })
            any_failed = True

    try:
        model_names = list(getattr(ocr, "model_names", []) or [])
    except Exception:
        model_names = []

    payload = {
        "status": "failed" if any_failed and not any(p["status"] == "ok" for p in pages)
                  else ("partial" if any_failed else "ok"),
        "init_seconds": init_seconds,
        "paddle_version": __import__("paddle").__version__,
        "paddleocr_version": importlib.metadata.version("paddleocr"),
        "model_names": model_names,
        "pages": pages,
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
    print("OCR_SUBPROCESS_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
