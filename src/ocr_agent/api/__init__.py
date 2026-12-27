"""本机 FastAPI 服务（仅监听 127.0.0.1）。

接口契约遵循《核心技术与接口设计.md》第 9 节；阶段 1 的任务类型仅支持
``mock``（模拟耗时任务），``ask/extract/analyze/compare`` 的真实处理属后续阶段。

安全约定：
- 除无敏感信息的 ``GET /health`` 外，所有接口要求请求头 ``X-Access-Token``
  等于本次启动生成的随机令牌；令牌未配置时 fail closed；
- 接口只接收业务 ID 与上传文件，不接收任意磁盘路径；
- 原始 PDF 只读，导入时校验并另存副本（内容寻址存储）。
"""

from __future__ import annotations

import hashlib
import hmac
import os
import uuid
from datetime import datetime, timezone

import pymupdf
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from ocr_agent import config, db
from ocr_agent.parsing.cloud import (PROVIDER_DEEPSEEK, PROVIDER_MINERU,
                                     validate_task_consent)
from ocr_agent.parsing.runner import parse_result_payload, run_engine_matches
from ocr_agent.search.fts import search_clauses as fts_search_clauses
from ocr_agent.analysis.store import (
    get_analysis_run, get_findings, get_evidence_for_finding,
    get_reviews_for_finding, add_review, export_json, export_markdown)

MAX_UPLOAD_BYTES = 200 * 1024 * 1024
SUPPORTED_TASK_TYPES = ("mock", "parse", "analyze", "ask", "agent")


def _attach_ir_location(results: list) -> None:
    """为检索命中补充 IR 来源定位信息（归一化 bbox + precision）。

    - bbox 来自解析运行 IR 的 Source（0–1 归一化，local 原生/本地 OCR 可信，
      云端输出无坐标时为 None/ page_only）；
    - IR 加载失败时保持无 bbox 字段，GUI 退化为仅页级定位，不伪造位置。
    """
    if not results:
        return
    run_id = str(results[0].get("parse_run_id") or "")
    if not run_id:
        return
    try:
        from ocr_agent.parsing.runner import load_ir
        ir = load_ir(run_id)
    except Exception:
        return  # 无 IR 产物/加载失败：如实返回无坐标结果
    location: dict[tuple[str, int], dict] = {}
    for s in ir.sources:
        key = (s.node_id, s.page)
        if key not in location:  # 同节点同页取第一个来源
            location[key] = {"bbox": list(s.bbox) if s.bbox else None,
                             "precision": s.precision}
    for hit in results:
        info = location.get((str(hit.get("node_id")), int(hit.get("page_number", 0))))
        if info is not None:
            hit["bbox"] = info["bbox"]
            hit["precision"] = info["precision"]


def _err(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status_code, detail={"code": code, "message": message})


class TaskCreateRequest(BaseModel):
    type: str
    document_ids: list[str] = Field(default_factory=list)
    idempotency_key: str
    question: str | None = None   # 契约保留字段；mock/parse 任务不使用
    params: dict | None = None    # 阶段 2：parse 任务的引擎与云端授权记录


async def require_token(request: Request) -> None:
    expected = config.api_token()
    if not expected:
        raise _err(503, "AUTH_NOT_CONFIGURED", "API 未配置访问令牌，已拒绝服务")
    provided = request.headers.get("X-Access-Token", "")
    if not hmac.compare_digest(expected.encode("utf-8"), provided.encode("utf-8")):
        raise _err(401, "UNAUTHORIZED", "访问令牌缺失或不正确")


def _worker_state() -> dict:
    """读取 Worker 心跳并判定就绪状态。"""
    try:
        with db.session(config.db_path()) as conn:
            status = db.worker_status(conn)
    except Exception as exc:  # 数据库不可用时如实报告，不伪装就绪
        return {"ready": False, "last_heartbeat_at": None, "pid": None,
                "heartbeat_age_s": None, "error": type(exc).__name__}
    age = status["heartbeat_age_s"]
    ready = age is not None and age <= config.HEARTBEAT_STALE_S
    return {
        "ready": ready,
        "last_heartbeat_at": status["last_heartbeat_at"],
        "pid": status["pid"],
        "heartbeat_age_s": round(age, 2) if age is not None else None,
    }


def create_app() -> FastAPI:
    app = FastAPI(
        title="ocr-agent-contract local API",
        version=config.API_VERSION,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @app.exception_handler(HTTPException)
    async def _http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, dict) else {
            "code": "ERROR", "message": str(exc.detail)}
        return JSONResponse(status_code=exc.status_code, content={"error": detail})

    @app.exception_handler(RequestValidationError)
    async def _validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[:2]
        message = "；".join(
            f"{'.'.join(str(p) for p in e.get('loc', [])[1:])}: {e.get('msg', '')}" for e in first
        ) or "请求参数不合法"
        return JSONResponse(
            status_code=422,
            content={"error": {"code": "INVALID_REQUEST", "message": message}},
        )

    db_file = config.db_path()
    documents_dir = config.documents_dir()
    documents_dir.mkdir(parents=True, exist_ok=True)
    db.init_db(db_file)
    app.state.db_path = db_file

    @app.get("/health")
    async def health() -> dict:
        worker = _worker_state()
        return {
            "status": "ok",
            "api": {"ready": True, "version": config.API_VERSION},
            "worker": worker,
        }

    @app.post("/documents", dependencies=[Depends(require_token)])
    async def import_document(file: UploadFile = File(...)) -> JSONResponse:
        payload = await file.read()
        if len(payload) > MAX_UPLOAD_BYTES:
            raise _err(413, "DOCUMENT_TOO_LARGE", "文件超过 200MB 上限")
        if not payload.startswith(b"%PDF-"):
            raise _err(422, "INVALID_PDF", "文件不是 PDF（缺少 %PDF 文件头）")
        sha256 = hashlib.sha256(payload).hexdigest()

        original_name = file.filename or "unnamed.pdf"
        with db.session(db_file) as conn:
            existing = db.get_document_by_sha(conn, sha256)
        if existing:
            return _document_response(existing, status="exists", code=200)

        try:
            doc = pymupdf.open(stream=payload, filetype="pdf")
        except Exception as exc:
            raise _err(422, "INVALID_PDF", f"无法作为 PDF 打开：{type(exc).__name__}")
        try:
            if doc.needs_pass:
                raise _err(422, "ENCRYPTED_PDF", "加密 PDF 暂不支持导入（需先解密）")
            page_count = doc.page_count
            if page_count < 1:
                raise _err(422, "INVALID_PDF", "PDF 页数为 0，无法导入")
        finally:
            doc.close()

        rel_path = f"documents/{sha256}.pdf"
        target = config.data_dir() / rel_path
        tmp_path = target.with_suffix(".tmp")
        tmp_path.write_bytes(payload)  # 内容寻址另存副本；原文件不受影响
        os.replace(tmp_path, target)

        doc_id = f"doc-{uuid.uuid4().hex[:12]}"
        try:
            with db.session(db_file) as conn:
                db.insert_document(
                    conn,
                    doc_id=doc_id,
                    sha256=sha256,
                    original_name=original_name,
                    storage_rel_path=rel_path,
                    page_count=page_count,
                    size_bytes=len(payload),
                )
                created = db.get_document(conn, doc_id)
        except Exception:
            raise _err(500, "STORAGE_ERROR", "文档记录写入数据库失败")
        assert created is not None
        return _document_response(created, status="imported", code=201)

    def _document_response(doc: dict, *, status: str, code: int) -> JSONResponse:
        return JSONResponse(
            status_code=code,
            content={
                "document_id": doc["id"],
                "status": status,
                "sha256": doc["sha256"],
                "page_count": doc["page_count"],
                "size_bytes": doc["size_bytes"],
                "original_name": doc["original_name"],
            },
        )

    @app.get("/documents", dependencies=[Depends(require_token)])
    async def list_documents() -> dict:
        with db.session(db_file) as conn:
            docs = db.list_documents(conn)
        for doc in docs:
            doc["storage_path"] = str(config.data_dir() / doc["storage_rel_path"])
        return {"documents": docs}

    @app.get("/documents/{doc_id}", dependencies=[Depends(require_token)])
    async def get_document(doc_id: str) -> dict:
        with db.session(db_file) as conn:
            doc = db.get_document(conn, doc_id)
        if doc is None:
            raise _err(404, "DOCUMENT_NOT_FOUND", f"文档不存在: {doc_id}")
        doc = dict(doc)
        doc["storage_path"] = str(config.data_dir() / doc["storage_rel_path"])
        return doc

    @app.get("/documents/{doc_id}/file", dependencies=[Depends(require_token)])
    async def get_document_file(doc_id: str) -> FileResponse:
        with db.session(db_file) as conn:
            doc = db.get_document(conn, doc_id)
        if doc is None:
            raise _err(404, "DOCUMENT_NOT_FOUND", f"文档不存在: {doc_id}")
        path = config.data_dir() / doc["storage_rel_path"]
        if not path.is_file():
            raise _err(404, "DOCUMENT_FILE_MISSING", "文档存储文件缺失")
        return FileResponse(path, media_type="application/pdf", filename=doc["original_name"])

    @app.get("/documents/{doc_id}/parse-result", dependencies=[Depends(require_token)])
    async def get_document_parse_result(doc_id: str) -> dict:
        """该文档当前可用的解析结果（供打开文档时自动加载）。

        - 从最新有效解析（completed/partial 且有 IR）开始尝试；最新一次
          失败/产物损坏不会掩盖更早的可用结果（逐个回退，不覆盖历史）；
        - 载荷与 parse 任务 result 同形状，附 document_id 供 GUI 校验绑定；
        - 无可用解析时返回 available=false（明确"未解析"状态，不是错误）。
        """
        with db.session(db_file) as conn:
            if db.get_document(conn, doc_id) is None:
                raise _err(404, "DOCUMENT_NOT_FOUND", f"文档不存在: {doc_id}")
            rows = conn.execute(
                "SELECT id FROM parse_runs WHERE document_id=? "
                "AND ir_artifact IS NOT NULL AND status IN ('completed','partial') "
                "ORDER BY created_at DESC, id DESC",
                (doc_id,)).fetchall()
        skipped: list[str] = []
        for row in rows:
            try:
                payload = parse_result_payload(row["id"], strict_ir=True)
            except Exception as exc:  # IR 产物缺失/损坏：跳过该次，尝试更早的
                skipped.append(f"{row['id']}（{type(exc).__name__}）")
                continue
            payload["document_id"] = doc_id
            return {"available": True, "document_id": doc_id,
                    "parse_run_id": row["id"], "result": payload,
                    "skipped_runs": skipped}
        return {"available": False, "document_id": doc_id,
                "reason": "该文档尚无可用解析结果（未解析或解析均未成功）",
                "skipped_runs": skipped}

    @app.get("/documents/{doc_id}/search", dependencies=[Depends(require_token)])
    async def search_document(doc_id: str, q: str = "", run_id: str = "") -> dict:
        # 全部数据库访问必须在 session 块内完成（连接随块退出关闭；
        # 此前检索在块外复用已关闭连接，接口恒 500）
        with db.session(db_file) as conn:
            doc = db.get_document(conn, doc_id)
            if doc is None:
                raise _err(404, "DOCUMENT_NOT_FOUND", f"文档不存在: {doc_id}")
            results = fts_search_clauses(conn, doc_id, q.strip(),
                                         parse_run_id=run_id or None)
        _attach_ir_location(results)
        return {"results": results, "query": q}

    @app.get("/documents/{doc_id}/findings", dependencies=[Depends(require_token)])
    async def get_document_findings(doc_id: str) -> dict:
        # 证据与核验记录同样必须在 session 块内查询（同上，防止连接已关闭）
        with db.session(db_file) as conn:
            findings = get_findings(conn, doc_id)
            for f in findings:
                f["evidence_records"] = get_evidence_for_finding(conn, f["id"])
                f["reviews"] = get_reviews_for_finding(conn, f["id"])
            row = conn.execute(
                "SELECT id FROM analysis_runs WHERE document_id=? "
                "ORDER BY created_at DESC LIMIT 1", (doc_id,)).fetchone()
            analysis_run = get_analysis_run(conn, row["id"]) if row else None
        return {"document_id": doc_id, "findings": findings,
                "analysis_run": analysis_run}

    @app.post("/reviews", dependencies=[Depends(require_token)])
    async def create_review(body: dict) -> dict:
        finding_id = body.get("finding_id", "")
        action = body.get("action", "")
        if not finding_id or not action:
            raise _err(422, "INVALID_REQUEST", "finding_id 和 action 不能为空")
        with db.session(db_file) as conn:
            result = add_review(conn, finding_id, action,
                                original_value=body.get("original_value"),
                                corrected_value=body.get("corrected_value"),
                                note=body.get("note", ""))
        return result

    @app.get("/documents/{doc_id}/export", dependencies=[Depends(require_token)])
    async def export_analysis(doc_id: str, format: str = "json") -> object:
        with db.session(db_file) as conn:
            if format == "json":
                return export_json(conn, doc_id)
            elif format == "md":
                md = export_markdown(conn, doc_id)
                return {"markdown": md}
        raise _err(422, "INVALID_FORMAT", f"不支持的导出格式: {format}")

    @app.post("/tasks", dependencies=[Depends(require_token)])
    async def create_task(body: TaskCreateRequest) -> JSONResponse:
        key = body.idempotency_key.strip()
        if not key:
            raise _err(422, "INVALID_REQUEST", "idempotency_key 不能为空")
        if body.type not in SUPPORTED_TASK_TYPES:
            raise _err(
                422,
                "TASK_TYPE_UNSUPPORTED",
                f"支持 type='mock'/'parse'/'analyze'/'ask'（收到 {body.type!r}）；"
                "extract/compare 的真实处理将在后续阶段实现",
            )
        if body.type == "parse":
            params = body.params or {}
            parse_engine = params.get("engine", "local")
            if parse_engine not in ("local", "deepseek", "mineru"):
                raise _err(422, "INVALID_PARAMS",
                           f"parse 任务引擎非法: {parse_engine!r}（支持 local/deepseek/mineru）")
            if len(body.document_ids) != 1:
                raise _err(422, "INVALID_REQUEST",
                           "parse 任务必须且只能指定一个文档")
            with db.session(db_file) as conn:
                doc_record = db.get_document(conn, body.document_ids[0])
                # 幂等重放（同键已有任务）直接走末尾的 create_task 返回原任务，
                # 不适用防重复守卫；仅新键提交才做重复/已有结果校验
                replay_row = conn.execute(
                    "SELECT id FROM tasks WHERE idempotency_key=?",
                    (body.idempotency_key.strip(),)).fetchone()
                if replay_row is None:
                    # ---- 重复提交守卫（后端权威校验，不依赖界面按钮状态） ----
                    active = db.find_active_parse_task(
                        conn, body.document_ids[0], parse_engine)
                    if active is not None:
                        raise _err(409, "PARSE_TASK_DUPLICATE",
                                   f"该文档已有同引擎解析任务正在排队或运行"
                                   f"（任务 {active['id']}），请等待其完成后再试")
                    existing = (db.latest_valid_parse_run(conn, body.document_ids[0])
                                if doc_record is not None else None)
                    if (existing is not None and not params.get("force")
                            and run_engine_matches(existing["engine"], parse_engine)):
                        # 已有同引擎成功解析：重新执行必须显式确认（force=true）；
                        # 更换引擎（不同配置）不受此限制，历史 ParseRun 全部保留
                        raise _err(409, "PARSE_ALREADY_DONE",
                                   f"该文档已有同引擎解析结果（{existing['id']}，"
                                   f"{existing['created_at']}）。如确需重新解析，请在"
                                   "请求参数中明确 force=true（云端引擎将再次外发并可能产生费用）")
            if parse_engine in ("deepseek", "mineru"):
                # 后端第一道授权校验：无有效授权记录直接拒绝（零网络请求）
                provider = (PROVIDER_DEEPSEEK if parse_engine == "deepseek"
                            else PROVIDER_MINERU)
                pages_count = (doc_record or {}).get("page_count") or 0
                problems = validate_task_consent(
                    params.get("consent"), provider=provider,
                    pages_count=pages_count)
                if problems:
                    raise _err(422, "CLOUD_CONSENT_REQUIRED",
                               "云端解析缺少有效授权: " + "; ".join(problems))
        if body.type == "analyze":
            if len(body.document_ids) != 1:
                raise _err(422, "INVALID_REQUEST",
                           "analyze 任务必须且只能指定一个文档")
            # 合同分析可能把候选条款片段发给大模型：外发授权是第一道闸
            # （Worker 会再校验一次）。未授权时仍允许"仅规则分析"。
            analyze_params = body.params or {}
            analyze_engine = str(analyze_params.get("analyze_engine") or "auto")
            if analyze_engine not in ("auto", "rule", "llm"):
                raise _err(422, "INVALID_PARAMS",
                           f"analyze_engine 非法: {analyze_engine!r}"
                           "（支持 auto/rule/llm）")
            analyze_profile = str(analyze_params.get("analyze_profile") or "quick")
            if analyze_profile not in ("quick", "full"):
                raise _err(422, "INVALID_PARAMS",
                           f"analyze_profile 非法: {analyze_profile!r}"
                           "（支持 quick/full）")
            if analyze_engine != "rule":
                with db.session(db_file) as conn:
                    run_row = db.latest_valid_parse_run(conn, body.document_ids[0])
                parse_run_id = run_row["id"] if run_row else ""
                from ocr_agent.analysis.llm_extract import (
                    validate_analysis_llm_consent,
                )
                consent = analyze_params.get("analysis_llm_consent")
                if analyze_engine == "llm" and consent is None:
                    raise _err(422, "LLM_CONSENT_REQUIRED",
                               "合同分析需要大模型外发授权（analysis_llm_consent）；"
                               "或改用 analyze_engine=rule 以仅做规则抽取")
                if consent is not None:
                    problems = validate_analysis_llm_consent(
                        consent, document_id=body.document_ids[0],
                        parse_run_id=parse_run_id)
                    if problems:
                        raise _err(422, "LLM_CONSENT_REQUIRED",
                                   "合同分析外发授权无效: " + "; ".join(problems))
        if body.type == "ask":
            if len(body.document_ids) != 1:
                raise _err(422, "INVALID_REQUEST",
                           "ask 任务必须且只能指定一个文档")
            if not (body.params or {}).get("question", "").strip():
                raise _err(422, "INVALID_REQUEST", "ask 任务必须提供 question")
        if body.type == "agent":
            if len(body.document_ids) != 1:
                raise _err(422, "INVALID_REQUEST",
                           "agent 任务必须且只能指定一个文档")
            goal = (body.params or {}).get("goal", "")
            if not str(goal).strip():
                raise _err(422, "INVALID_REQUEST",
                           "agent 任务必须提供 goal（用户目标）")
            # Agent 会把目标与文档内容节选发给大模型：必须随带与本次任务
            # 绑定的有效授权（模型/服务商/目标/调用上限一致，仅本次有效）
            from ocr_agent.agent.llm import validate_agent_llm_consent
            problems = validate_agent_llm_consent(
                (body.params or {}).get("llm_consent"), goal=str(goal))
            if problems:
                raise _err(422, "LLM_CONSENT_REQUIRED",
                           "Agent 大模型调用缺少有效授权: " + "; ".join(problems))
        with db.session(db_file) as conn:
            for doc_id in body.document_ids:
                if db.get_document(conn, doc_id) is None:
                    raise _err(404, "DOCUMENT_NOT_FOUND", f"文档不存在: {doc_id}")
            task, created = db.create_task(
                conn,
                task_id=f"task-{uuid.uuid4().hex[:12]}",
                type=body.type,
                document_ids=body.document_ids,
                idempotency_key=key,
                params=body.params,
            )
        return JSONResponse(
            status_code=201 if created else 200,
            content={"task_id": task["id"], "status": task["status"],
                     "duplicate": not created},
        )

    @app.get("/tasks", dependencies=[Depends(require_token)])
    async def list_tasks() -> dict:
        with db.session(db_file) as conn:
            tasks = db.list_tasks(conn)
        return {"tasks": tasks}

    @app.get("/tasks/{task_id}", dependencies=[Depends(require_token)])
    async def get_task(task_id: str) -> dict:
        with db.session(db_file) as conn:
            task = db.get_task(conn, task_id, include_events=True)
        if task is None:
            raise _err(404, "TASK_NOT_FOUND", f"任务不存在: {task_id}")
        return task

    @app.post("/tasks/{task_id}/cancel", dependencies=[Depends(require_token)])
    async def cancel_task(task_id: str) -> dict:
        with db.session(db_file) as conn:
            state, task = db.request_cancel(conn, task_id)
        if state == "not_found":
            raise _err(404, "TASK_NOT_FOUND", f"任务不存在: {task_id}")
        assert task is not None
        return {"task_id": task_id, "cancel_state": state, "status": task["status"]}

    @app.post("/shutdown", dependencies=[Depends(require_token)])
    async def shutdown() -> dict:
        server = getattr(app.state, "uvicorn_server", None)
        if server is None:
            raise _err(503, "SHUTDOWN_UNAVAILABLE", "当前运行方式不支持优雅关闭")
        server.should_exit = True
        return {"status": "shutting_down"}

    return app
