"""一次性重构脚本：从 parse_pdf 提取三段引擎分支 → 注册表分发的 stage 函数。"""
import sys

PATH = "src/ocr_agent/parsing/runner.py"
text = open(PATH, encoding="utf-8").read()
lines = text.splitlines(keepends=True)

# --- 定位三段分支的行号（1 起 → 0 起索引） ---
ds_start = next(i for i, l in enumerate(lines)
                if 'if document_error is None and engine == "deepseek":' in l)
mu_start = next(i for i, l in enumerate(lines)
                if 'if document_error is None and engine == "mineru":' in l)
stage3 = next(i for i, l in enumerate(lines) if "阶段三" in l and "----" in l)

# local 分支的 if False: 行
local_if = next(i for i, l in enumerate(lines) if 'engine == "local" and scan_indexes' in l)

# 提取分支体（去掉外层 if 行）
ds_body = lines[ds_start + 1:mu_start]
mu_body = lines[mu_start + 1:stage3]
local_body = lines[local_if + 1:ds_start]

def dedent(body):
    return [l[4:] if l.startswith("    ") else l for l in body]

def to_ctx(body):
    out = []
    for l in body:
        # 变量引用替换（ctx 化）
        for old, new in [
            ("available = ocr_engine.resolve_available(ocr_config)",
             "available = ocr_engine.resolve_available(ctx.ocr_config)"),
            ("OCR_AGENT_OCR_ENGINE={ocr_config.engine}",
             "OCR_AGENT_OCR_ENGINE={ctx.ocr_config.engine}"),
            ('raw["ocr_note"] = ocr_note', 'ctx.raw["ocr_note"] = ocr_note'),
            ("for page_index in scan_indexes:", "for page_index in ctx.scan_indexes:"),
            ("page_statuses[str(page_index)]", "ctx.page_statuses[str(page_index)]"),
            ("ocr_engine.extract_page_image(pdf_path, page_index, ocr_images_dir)",
             "ocr_engine.extract_page_image(ctx.pdf_path, page_index, ctx.ocr_images_dir)"),
            ("cancel_callback is not None and cancel_callback()",
             "ctx.cancel_callback is not None and ctx.cancel_callback()"),
            ("ocr_engine.run_ocr(images, ocr_config, available)",
             "ocr_engine.run_ocr(images, ctx.ocr_config, available)"),
            ('(run_dir / "ocr_raw.json")', '(ctx.run_dir / "ocr_raw.json")'),
            ('cfg["ocr_engine"] = ocr_result.engine',
             'ctx.cfg["ocr_engine"] = ocr_result.engine'),
            ("failed_pages.append(page_index)", "ctx.failed_pages.append(page_index)"),
            ('raw["pages"].append({', 'ctx.raw["pages"].append({'),
            ("page_notes.setdefault(page_index, [])",
             "ctx.page_notes.setdefault(page_index, [])"),
            ("cloud_pages[page_index] = blocks", "ctx.cloud_pages[page_index] = blocks"),
            ("coordinate_check[", "ctx.coordinate_check["),
            ("client = cloud_client or ", "client = ctx.cloud_client_used or "),
            ("cloud_client_used = client", "ctx.cloud_client_used = client"),
            ("cancel_callback=cancel_callback", "cancel_callback=ctx.cancel_callback"),
            ("consent_callback=consent_callback", "consent_callback=ctx.consent_callback"),
            ("pages=tuple(requested)", "pages=tuple(ctx.requested)"),
            ("for page_index in requested:", "for page_index in ctx.requested:"),
            ('client.parse_pdf(\n            pdf_path,', 'client.parse_pdf(\n            ctx.pdf_path,'),
            ("out_dir=run_dir /", "out_dir=ctx.run_dir /"),
            ('raw["mineru_error"]', 'ctx.raw["mineru_error"]'),
            ('raw["batch_id"]', 'ctx.raw["batch_id"]'),
            ("_verify_mineru_coords(mineru_result, requested, page_geometry)",
             "_verify_mineru_coords(mineru_result, ctx.requested, ctx.page_geometry)"),
            ("_mineru_page_sizes(layout_summary, page_geometry, requested)",
             "_mineru_page_sizes(layout_summary, ctx.page_geometry, ctx.requested)"),
        ]:
            l = l.replace(old, new)
        out.append(l)
    return out

# 构建 stage 函数
local_code = "\n".join([
    "def _stage_run_local(ctx) -> None:",
    '    """本地 OCR 识别（外部脚本方案；扫描页清单来自主体分类）。"""',
]) + "\n" + "".join(to_ctx(local_body)) + "\n"

ds_code = "\n".join([
    "def _stage_run_deepseek(ctx) -> None:",
    '    """DeepSeek-OCR 云端逐页识别（取消看门狗、逐次授权、坐标核实）。"""',
]) + "\n" + "".join(to_ctx(ds_body)) + "\n"

mu_code = "\n".join([
    "def _stage_run_mineru(ctx) -> None:",
    '    """MinerU 云端整本解析（保留自有上传/轮询调用方式）。"""',
]) + "\n" + "".join(to_ctx(mu_body)) + "\n"

# local 分支的 ocr_result/ocr_note 回写（在函数体内额外处理）
local_code = local_code.replace(
    'ctx.cfg["ocr_engine"] = ocr_result.engine\n',
    'ctx.cfg["ocr_engine"] = ocr_result.engine\n    ctx.ocr_result = ocr_result\n')
local_code = local_code.replace(
    "        ocr_note = (f\"OCR 引擎不可用",
    "        ctx.ocr_note = (f\"OCR 引擎不可用")
local_code = local_code.replace(
    '            ocr_note = f"OCR 执行失败',
    '            ctx.ocr_note = f"OCR 执行失败')

# deepseek 的 ocr_note 变量（空结果提示用 page_notes ✓ 无需改）

# mineru 的 document_error 回写
mu_text = "".join(mu_body)
mu_code = mu_code.replace(
    'document_error = f"{exc.code}: {exc.message}"',
    'ctx.document_error = f"{exc.code}: {exc.message}"')

# 组装 stage 函数块（插入 parse_pdf 之前）
stage_block = ("\n\n# ---- 任务包架构整改：三段引擎识别逻辑从 parse_pdf 分支提取为"
               " stage 函数 ----\n"
               "# （由 ocr_registry.py 的 EngineSpec 注册；ParseStageContext 持有共享上下文）\n\n"
               + local_code + "\n" + ds_code + "\n" + mu_code + "\n\n"
               + "register_engine(EngineSpec(\n"
               + '    engine_id="local", display_name="本地 OCR（离线）",\n'
               + "    config_fields={}, capability=\"text\",\n"
               + '    matches=lambda run_engine, request_engine: request_engine == "local",\n'
               + "    run=_stage_run_local,\n))\n"
               + "register_engine(EngineSpec(\n"
               + '    engine_id="deepseek", display_name="DeepSeek-OCR 云端",\n'
               + "    config_fields={}, capability=\"text+coords\",\n"
               + '    matches=lambda run_engine, request_engine: request_engine == "deepseek",\n'
               + "    run=_stage_run_deepseek,\n))\n"
               + "register_engine(EngineSpec(\n"
               + '    engine_id="mineru", display_name="MinerU 云端",\n'
               + "    config_fields={}, capability=\"text+coords\",\n"
               + '    matches=lambda run_engine, request_engine: request_engine == "mineru",\n'
               + "    run=_stage_run_mineru,\n))\n\n")

# parse_pdf 主体：三分支替换为 ctx 分发
# 找到 local 分支的 if 行
local_if_text = lines[local_if].rstrip("\n")
# deepseek 前面的 if False: 行
ds_dispatch = lines[ds_start].rstrip("\n")
# mineru 行
mu_dispatch = lines[mu_start].rstrip("\n")

dispatch_block = '''    stage_ctx = ParseStageContext(
        engine=engine, document=document, pdf_path=pdf_path,
        requested=requested, run_dir=run_dir, ocr_images_dir=ocr_images_dir,
        raw=raw, page_geometry=page_geometry, page_statuses=page_statuses,
        failed_pages=failed_pages, page_notes=page_notes,
        page_origin=page_origin, native_nodes=native_nodes,
        scan_indexes=scan_indexes, cloud_pages=cloud_pages,
        coordinate_check=coordinate_check, ocr_config=ocr_config, cfg=cfg,
        cancel_callback=cancel_callback, consent_callback=consent_callback,
        cloud_client_used=cloud_client_used, ocr_result=ocr_result,
        document_error=document_error,
    )
    stage = resolve_engine(engine)
    if document_error is None and stage is not None:
        stage.run(stage_ctx)
    cloud_client_used = stage_ctx.cloud_client_used
    ocr_result = stage_ctx.ocr_result
    ocr_note = stage_ctx.ocr_note
    document_error = stage_ctx.document_error

'''

# 重组文件：
# L[0:local_if]（local if False: 之前） + dispatch_block + stage_block + L[stage3:]
head = "".join(lines[:local_if])
tail = "".join(lines[stage3:])
new_text = head + dispatch_block + "\n" + stage_block + "\n" + tail
open(PATH, "w", encoding="utf-8", newline="").write(new_text)
print("rewritten:", len(new_text.splitlines()), "lines")
