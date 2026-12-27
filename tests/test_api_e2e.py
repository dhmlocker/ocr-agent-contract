"""阶段 1 验收自动化测试（真实启动 API 与 Worker 子进程，非 mock 返回）。

覆盖：健康检查与令牌鉴权、文档导入（含加密/非法拒绝、SQLite 落库、原件不动）、
任务校验、mock 任务生命周期与串行排队、取消（排队/运行中）、幂等键、
Worker 中断恢复、优雅关闭。全部使用阶段 0 合成样本，不涉及真实合同。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path

import httpx
import pymupdf
import pytest

from conftest import NATIVE_PDF, SCANNED_PDF, wait_task_status
from ocr_agent.agent.llm import describe_llm_call
from ocr_agent.parsing.cloud import PROVIDER_DEEPSEEK


def _upload(client: httpx.Client, path: Path) -> httpx.Response:
    return client.post(
        "/documents",
        files={"file": (path.name, path.read_bytes(), "application/pdf")},
    )


def _llm_consent(goal: str) -> dict:
    """构造与当前配置一致的 Agent 大模型授权记录（测试进程与 API/Worker
    子进程共享同一环境变量，provider/model 推导一致）。"""
    info = describe_llm_call(goal, 10)
    return {"granted": True, "provider": info["provider"],
            "model": info["model"], "goal": goal,
            "max_rounds": info["max_rounds"],
            "granted_at": "2026-11-10T00:00:00+00:00"}


def test_health_and_token_auth(cluster, api):
    # /health 无需令牌，可区分 API 与 Worker 就绪状态
    r = httpx.get(f"{cluster.base_url}/health", timeout=3.0, trust_env=False)
    assert r.status_code == 200
    payload = r.json()
    assert payload["api"]["ready"] is True
    assert payload["worker"]["ready"] is False  # 尚未启动 Worker

    # 无令牌 / 错令牌的受保护接口被拒绝
    for headers in ({}, {"X-Access-Token": "wrong-token"}):
        r = httpx.post(
            f"{cluster.base_url}/tasks",
            json={"type": "mock", "document_ids": [], "idempotency_key": "k"},
            headers=headers, timeout=3.0, trust_env=False,
        )
        assert r.status_code == 401
        assert r.json()["error"]["code"] == "UNAUTHORIZED"


def test_document_import_native_and_scanned(cluster, api):
    before = {
        p: (p.stat().st_size, p.stat().st_mtime_ns)
        for p in (NATIVE_PDF, SCANNED_PDF)
    }
    r = _upload(api, NATIVE_PDF)
    assert r.status_code == 201
    native = r.json()
    assert native["status"] == "imported"
    assert native["sha256"] == hashlib.sha256(NATIVE_PDF.read_bytes()).hexdigest()
    assert native["page_count"] == 2

    scanned = _upload(api, SCANNED_PDF).json()
    assert scanned["page_count"] == 2

    # 重复导入同一内容 → exists，不产生第二个文档
    r3 = _upload(api, NATIVE_PDF)
    assert r3.status_code == 200
    assert r3.json()["status"] == "exists"
    assert r3.json()["document_id"] == native["document_id"]

    # 文档信息接口
    doc = api.get(f"/documents/{native['document_id']}").json()
    assert doc["page_count"] == 2
    assert Path(doc["storage_path"]).is_file()

    # 受控文件读取
    r5 = api.get(f"/documents/{native['document_id']}/file")
    assert r5.status_code == 200
    assert r5.headers["content-type"].startswith("application/pdf")
    assert r5.content == NATIVE_PDF.read_bytes()

    # SQLite 中可读；WAL 已启用
    db_file = cluster.data_dir / "ocr.db"
    assert db_file.is_file()
    conn = sqlite3.connect(str(db_file))
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        rows = conn.execute("SELECT sha256, page_count FROM documents").fetchall()
        assert len(rows) == 2
        assert {row[0] for row in rows} == {native["sha256"], scanned["sha256"]}
    finally:
        conn.close()

    # 原始 PDF 未被修改（大小与修改时间不变）
    for path, (size, mtime_ns) in before.items():
        assert path.stat().st_size == size
        assert path.stat().st_mtime_ns == mtime_ns


def test_import_rejects_invalid_and_encrypted(cluster, api, tmp_path):
    r = api.post(
        "/documents",
        files={"file": ("fake.pdf", b"hello not a pdf", "application/pdf")},
    )
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "INVALID_PDF"

    enc_path = tmp_path / "encrypted.pdf"
    doc = pymupdf.open(str(NATIVE_PDF))
    doc.save(
        str(enc_path),
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner-secret",
        user_pw="user-secret",
    )
    doc.close()
    r2 = _upload(api, enc_path)
    assert r2.status_code == 422
    assert r2.json()["error"]["code"] == "ENCRYPTED_PDF"


def test_task_request_validation(cluster, api):
    r = api.post("/tasks", json={"type": "compare", "document_ids": [], "idempotency_key": "k1"})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "TASK_TYPE_UNSUPPORTED"

    r2 = api.post("/tasks", json={"type": "mock", "document_ids": []})
    assert r2.status_code == 422
    assert r2.json()["error"]["code"] == "INVALID_REQUEST"

    r3 = api.post("/tasks", json={
        "type": "mock", "document_ids": ["doc-unknown"], "idempotency_key": "k2"})
    assert r3.status_code == 404
    assert r3.json()["error"]["code"] == "DOCUMENT_NOT_FOUND"


def test_mock_task_lifecycle(cluster, api, worker):
    r = api.post("/tasks", json={"type": "mock", "document_ids": [], "idempotency_key": "life-1"})
    assert r.status_code == 201
    task_id = r.json()["task_id"]

    # 只对最终状态与权威事件记录断言，不做"提交后瞬间必须是 queued"的瞬时假设
    task, _observations = wait_task_status(api, task_id, {"completed"}, timeout_s=45)
    assert task["progress"] == 100.0
    assert task["result"]["type"] == "mock"

    events = task["events"]
    assert any(e["from_status"] is None and e["to_status"] == "queued" for e in events), \
        "应有任务创建（queued）事件"
    assert any(e["from_status"] == "queued" and e["to_status"] == "running" for e in events), \
        "应有 Worker 领取（running）事件"
    assert any(e["to_status"] == "completed" for e in events), "应有完成事件"
    assert len([e for e in events if "模拟步骤" in e["detail"]]) == 10, "应有 10 条步骤事件"


def test_local_api_ignores_system_proxy(cluster, monkeypatch):
    """回归（代理安全）：GUI 客户端禁用环境代理——即使设置了 HTTP(S)_PROXY，
    本机请求与访问令牌也不会发往系统代理。"""
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
                 "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")  # 不可达的代理端口

    from ocr_agent.gui.api_client import ApiClient

    client = ApiClient(cluster.base_url, cluster.token, timeout=3.0)
    try:
        payload = client.health()
        assert payload["api"]["ready"] is True
        assert client.list_documents() == {"documents": []}
    finally:
        client.close()


def test_single_concurrency_and_queue(cluster, api, worker):
    r_a = api.post("/tasks", json={"type": "mock", "document_ids": [], "idempotency_key": "seq-a"})
    r_b = api.post("/tasks", json={"type": "mock", "document_ids": [], "idempotency_key": "seq-b"})
    a_id, b_id = r_a.json()["task_id"], r_b.json()["task_id"]

    saw_b_queued_while_a_running = False
    a_done = b_done = False
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline and not (a_done and b_done):
        task_a = api.get(f"/tasks/{a_id}").json()
        task_b = api.get(f"/tasks/{b_id}").json()
        if task_a["status"] == "running" and task_b["status"] == "queued":
            saw_b_queued_while_a_running = True
        a_done = task_a["status"] == "completed"
        b_done = task_b["status"] == "completed"
        time.sleep(0.15)
    assert a_done and b_done, "两个任务最终都应完成"
    task_a = api.get(f"/tasks/{a_id}").json()
    task_b = api.get(f"/tasks/{b_id}").json()
    # 串行的结构性保证：单 Worker 顺序领取，B 完成时 A 必已完成
    assert task_b["started_at"] >= task_a["finished_at"] or saw_b_queued_while_a_running, \
        "单 Worker 串行验证失败"


def test_cancel_queued_task(cluster, api):
    r = api.post("/tasks", json={"type": "mock", "document_ids": [], "idempotency_key": "cq-1"})
    task_id = r.json()["task_id"]
    c = api.post(f"/tasks/{task_id}/cancel")
    assert c.status_code == 200
    assert c.json()["cancel_state"] == "cancelled"

    task = api.get(f"/tasks/{task_id}").json()
    assert task["status"] == "cancelled"
    assert "排队" in (task["stop_reason"] or "")
    assert task["started_at"] is None

    # Worker 启动后不得再执行已取消的任务
    proc = cluster.start_worker()
    try:
        cluster.wait_worker_ready(api, timeout_s=15)
        time.sleep(1.5)
        assert api.get(f"/tasks/{task_id}").json()["status"] == "cancelled"
    finally:
        cluster.stop_worker(proc)


def test_cancel_running_task(cluster, api, worker):
    r = api.post("/tasks", json={"type": "mock", "document_ids": [], "idempotency_key": "cr-1"})
    task_id = r.json()["task_id"]
    task, observations = wait_task_status(api, task_id, {"running"}, timeout_s=10)

    c = api.post(f"/tasks/{task_id}/cancel")
    assert c.status_code == 200
    # 运行中任务取消：立即置为 cancelled（界面不再等待模型返回）
    assert c.json()["cancel_state"] == "cancelled"

    final, observations2 = wait_task_status(api, task_id, {"cancelled"}, timeout_s=15)
    all_statuses = [s for s, _ in observations + observations2]
    assert "completed" not in all_statuses, "取消的任务不得被标记为 completed"
    assert "取消" in (final["stop_reason"] or "")


def test_idempotency_key(cluster, api):
    r1 = api.post("/tasks", json={"type": "mock", "document_ids": [], "idempotency_key": "idem-x"})
    assert r1.status_code == 201
    r2 = api.post("/tasks", json={"type": "mock", "document_ids": [], "idempotency_key": "idem-x"})
    assert r2.status_code == 200
    assert r2.json()["duplicate"] is True
    assert r2.json()["task_id"] == r1.json()["task_id"]
    r3 = api.post("/tasks", json={"type": "mock", "document_ids": [], "idempotency_key": "idem-y"})
    assert r3.status_code == 201
    assert r3.json()["task_id"] != r1.json()["task_id"]

    conn = sqlite3.connect(str(cluster.data_dir / "ocr.db"))
    try:
        count = conn.execute(
            "SELECT COUNT(*) FROM tasks WHERE idempotency_key='idem-x'"
        ).fetchone()[0]
        assert count == 1, "同一幂等键只允许一条逻辑任务"
    finally:
        conn.close()


def test_worker_interruption_marked_failed(cluster, api, worker):
    r = api.post("/tasks", json={"type": "mock", "document_ids": [], "idempotency_key": "int-1"})
    task_id = r.json()["task_id"]
    wait_task_status(api, task_id, {"running"}, timeout_s=10)

    # 强杀 Worker（模拟进程中断）；/health 应随之显示 Worker 未就绪
    worker.terminate()
    worker.wait(timeout=5)
    cluster.wait_worker_gone(api, timeout_s=10)

    # 重启 Worker → 启动检查把中断任务标记为 failed 并写明原因
    proc2 = cluster.start_worker()
    try:
        cluster.wait_worker_ready(api, timeout_s=15)
        final, _ = wait_task_status(api, task_id, {"failed"}, timeout_s=15)
        assert "中断" in (final["stop_reason"] or "")
        assert not (final["result"] or {}).get("type") == "mock", "中断任务不得携带完成结果"
    finally:
        cluster.stop_worker(proc2)


def test_graceful_shutdown_endpoint(cluster, api):
    r = api.post("/shutdown")
    assert r.status_code == 200
    assert r.json()["status"] == "shutting_down"
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if cluster.api_proc and cluster.api_proc.poll() is not None:
            break
        time.sleep(0.2)
    assert cluster.api_proc is not None
    assert cluster.api_proc.poll() is not None, "API 应在 shutdown 后退出"


def test_parse_task_cloud_consent_required(cluster, api):
    """后端授权校验：DeepSeek-OCR 解析任务缺授权记录 → 422，零网络请求。"""
    doc = _upload(api, NATIVE_PDF).json()
    r = api.post("/tasks", json={
        "type": "parse", "document_ids": [doc["document_id"]],
        "idempotency_key": "pc-1", "params": {"engine": "deepseek"}})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "CLOUD_CONSENT_REQUIRED"


def test_parse_task_local_engine_e2e(cluster, api, worker):
    doc = _upload(api, NATIVE_PDF).json()
    r = api.post("/tasks", json={
        "type": "parse", "document_ids": [doc["document_id"]],
        "idempotency_key": "pl-1", "params": {"engine": "local"}})
    assert r.status_code == 201
    task, _ = wait_task_status(api, r.json()["task_id"], {"completed"}, timeout_s=45)
    result = task["result"]
    assert result["type"] == "parse"
    assert result["parse_status"] == "completed"
    assert result["engine"] == "pymupdf-text"
    assert result["pages"]["0"]["nodes"] > 0
    assert result["pages"]["1"]["text"]


def test_search_findings_export_endpoints_after_real_tasks(cluster, api, worker):
    """回归（真实界面检索/分析不可用的根因）：/search 与 /findings 曾在
    db.session 块外复用已关闭的连接，接口恒 500，模块级测试无法暴露。
    本测试经真实 API 子进程全流程验证：解析→检索→分析→findings→核验→导出。"""
    doc = _upload(api, NATIVE_PDF).json()
    doc_id = doc["document_id"]

    # 本地解析 → 建立全文索引
    r = api.post("/tasks", json={
        "type": "parse", "document_ids": [doc_id],
        "idempotency_key": "sfe-1", "params": {"engine": "local"}})
    assert r.status_code == 201
    wait_task_status(api, r.json()["task_id"], {"completed"}, timeout_s=45)

    # 全文检索：中文关键词命中，携带页码/引用，且严格限定当前文档
    r = api.get(f"/documents/{doc_id}/search", params={"q": "合同"})
    assert r.status_code == 200, r.text
    hits = r.json()["results"]
    assert hits, "中文关键词应命中已索引内容"
    assert all("page_number" in h and "quote" in h for h in hits)
    assert all(h["document_id"] == doc_id for h in hits)
    # 原生解析的 IR 来源带归一化 bbox → 命中应携带可信定位信息
    assert all("bbox" in h and "precision" in h for h in hits), \
        "检索命中应携带 IR 定位信息字段"
    assert any(h.get("bbox") and h.get("precision") == "block" for h in hits), \
        "原生解析命中应至少有一条可信 bbox（可高亮）"
    assert all(
        (h.get("bbox") is None) or
        (len(h["bbox"]) == 4 and all(0 <= v <= 1 for v in h["bbox"])
         and h["bbox"][0] < h["bbox"][2] and h["bbox"][1] < h["bbox"][3])
        for h in hits), "bbox 必须为归一化 0–1 且左上/右下关系成立"

    # 文档隔离：未解析文档检索不应命中其他文档内容
    doc2 = _upload(api, SCANNED_PDF).json()
    r2 = api.get(f"/documents/{doc2['document_id']}/search", params={"q": "合同"})
    assert r2.status_code == 200
    assert all(h["document_id"] == doc2["document_id"]
               for h in r2.json()["results"])

    # 合同分析 → findings（此前证据/核验在连接关闭后查询，恒 500）
    r = api.post("/tasks", json={
        "type": "analyze", "document_ids": [doc_id],
        "idempotency_key": "sfe-2"})
    assert r.status_code == 201
    wait_task_status(api, r.json()["task_id"], {"completed"}, timeout_s=45)
    r = api.get(f"/documents/{doc_id}/findings")
    assert r.status_code == 200, r.text
    findings = r.json()["findings"]
    assert findings, "分析完成后应有字段提取结果"
    for f in findings:
        assert "evidence_records" in f and "reviews" in f
    assert any(f.get("field_name") == "party_a" for f in findings)

    # 人工核验 API：确认一条 → findings 中应出现核验记录
    target = next(f for f in findings if f.get("review_status") == "pending")
    r = api.post("/reviews", json={"finding_id": target["id"],
                                   "action": "confirmed",
                                   "note": "API 回归测试"})
    assert r.status_code == 200, r.text
    r = api.get(f"/documents/{doc_id}/findings")
    reviewed = next(f for f in r.json()["findings"] if f["id"] == target["id"])
    assert reviewed["review_status"] == "confirmed"
    assert any(rv["action"] == "confirmed" for rv in reviewed["reviews"])

    # 导出：JSON 与 Markdown 均可用
    r = api.get(f"/documents/{doc_id}/export", params={"format": "json"})
    assert r.status_code == 200 and r.json()["findings"]
    r = api.get(f"/documents/{doc_id}/export", params={"format": "md"})
    assert r.status_code == 200 and "合同分析报告" in r.json()["markdown"]


def test_agent_task_e2e_with_scripted_llm(cluster, api, tmp_path):
    """agent 任务全链路（真实 API/Worker 子进程 + 真实工具执行）。

    仅 LLM 决策层脚本化（OCR_AGENT_LLM_MOCK_SCRIPT 测试钩子，零网络）；
    工具（get_document_info/search_text）在 Worker 内真实执行。
    """
    doc = _upload(api, NATIVE_PDF).json()
    doc_id = doc["document_id"]

    mock = tmp_path / "llm_script.json"
    mock.write_text(json.dumps([
        {"thought": "先确认文档状态", "tool": "get_document_info",
         "params": {"document_id": doc_id}},
        {"thought": "检索总价款条款", "tool": "search_text",
         "params": {"document_id": doc_id, "query": "总价款"}},
        {"thought": "证据充分", "final": {
            "answer": "人民币壹拾万元整（￥100,000.00）",
            "confidence": "high",
            "evidence": [{"page_number": 0,
                          "quote": "本合同总价款为人民币壹拾万元整"}],
            "stop_reason": "完成"}},
    ], ensure_ascii=False), encoding="utf-8")
    # 先启动带脚本钩子的 Worker（parse 与 agent 均由它串行执行）
    worker = cluster.start_worker(
        env_extra={"OCR_AGENT_LLM_MOCK_SCRIPT": str(mock)})
    try:
        cluster.wait_worker_ready(api, timeout_s=15)
        # 真实解析，使检索能命中
        r = api.post("/tasks", json={
            "type": "parse", "document_ids": [doc_id],
            "idempotency_key": "ag-pre", "params": {"engine": "local"}})
        assert r.status_code == 201
        wait_task_status(api, r.json()["task_id"], {"completed"}, timeout_s=45)

        r = api.post("/tasks", json={
            "type": "agent", "document_ids": [doc_id],
            "idempotency_key": "ag-1",
            "params": {"goal": "合同总价款是多少？给出依据。",
                       "llm_consent": _llm_consent("合同总价款是多少？给出依据。")}})
        assert r.status_code == 201
        task, _ = wait_task_status(api, r.json()["task_id"], {"completed"},
                                   timeout_s=120)
        result = task["result"]
        assert result["type"] == "agent"
        assert result["final"]["answer"].startswith("人民币壹拾万元整")
        assert result["final"]["confidence"] == "high"
        assert [s["tool"] for s in result["steps"]] == [
            "get_document_info", "search_text", "final"]
        # 工具真实执行：检索步骤的结果摘要包含真实命中
        search_step = result["steps"][1]
        assert search_step["ok"] and "壹拾万" in search_step["result_summary"]
        assert result["finding_id"]
        # 参数校验：缺少 goal → 422
        r2 = api.post("/tasks", json={
            "type": "agent", "document_ids": [doc_id],
            "idempotency_key": "ag-2"})
        assert r2.status_code == 422
        assert r2.json()["error"]["code"] == "INVALID_REQUEST"
        # 授权校验：缺少 llm_consent → 422 LLM_CONSENT_REQUIRED（不创建任务）
        r4 = api.post("/tasks", json={
            "type": "agent", "document_ids": [doc_id],
            "idempotency_key": "ag-4",
            "params": {"goal": "合同总价款是多少？给出依据。"}})
        assert r4.status_code == 422
        assert r4.json()["error"]["code"] == "LLM_CONSENT_REQUIRED"
        # 授权校验：模型与当前配置不一致 → 422（防止授权换模型）
        bad_consent = _llm_consent("合同总价款是多少？给出依据。")
        bad_consent["model"] = "some-other/model"
        r5 = api.post("/tasks", json={
            "type": "agent", "document_ids": [doc_id],
            "idempotency_key": "ag-5",
            "params": {"goal": "合同总价款是多少？给出依据。",
                       "llm_consent": bad_consent}})
        assert r5.status_code == 422
        assert r5.json()["error"]["code"] == "LLM_CONSENT_REQUIRED"
        # Agent 答案落库为 kind=agent finding，可在分析链路查看
        r3 = api.get(f"/documents/{doc_id}/findings")
        kinds = [f.get("kind") for f in r3.json()["findings"]]
        assert "agent" in kinds
        agent_finding = next(f for f in r3.json()["findings"]
                             if f["kind"] == "agent")
        assert agent_finding["value"].startswith("人民币壹拾万元整")
        assert agent_finding["evidence_records"]
    finally:
        pass


def test_parse_task_deepseek_mock_e2e(cluster, api, tmp_path, monkeypatch):
    """Worker 全流程（模拟云端响应，零网络）：授权→上传→IR 产物落盘。"""
    mock_file = tmp_path / "mock.json"
    mock_file.write_text(json.dumps({
        "content": "<|grounding|>合成测试合同\n<|ref|>第一条 合同双方<|det|>[[10,10,200,30]]\n甲方：测试甲。"
    }), encoding="utf-8")
    monkeypatch.setenv("OCR_AGENT_DEEPSEEK_MOCK_RESPONSE", str(mock_file))
    worker = cluster.start_worker(env_extra={
        "OCR_AGENT_DEEPSEEK_MOCK_RESPONSE": str(mock_file)})
    try:
        cluster.wait_worker_ready(api, timeout_s=15)
        doc = _upload(api, NATIVE_PDF).json()
        consent = {"granted": True, "provider": PROVIDER_DEEPSEEK,
                   "pages_count": doc["page_count"],
                   "granted_at": "2026-11-07T00:00:00+00:00"}
        r = api.post("/tasks", json={
            "type": "parse", "document_ids": [doc["document_id"]],
            "idempotency_key": "pd-1",
            "params": {"engine": "deepseek", "consent": consent}})
        assert r.status_code == 201
        task, _ = wait_task_status(api, r.json()["task_id"], {"completed"},
                                   timeout_s=45)
        result = task["result"]
        assert result["type"] == "parse"
        assert result["parse_status"] == "completed"
        assert "deepseek-ocr-cloud" in result["engine"]
        assert result["pages"]["0"]["text"], "应包含识别文字预览"

        # ParseRun 与 IR 产物真实落盘
        conn = sqlite3.connect(str(cluster.data_dir / "ocr.db"))
        try:
            row = conn.execute(
                "SELECT ir_artifact FROM parse_runs WHERE document_id=?",
                (doc["document_id"],)).fetchone()
        finally:
            conn.close()
        assert row and Path(row[0]).is_file()
    finally:
        cluster.stop_worker(worker)
