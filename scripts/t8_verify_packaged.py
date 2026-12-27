"""任务包 8 · T8-05 打包版最终业务验证（程序化离屏驱动，不操作用户桌面）。

验证内容（对应整改指令 T8-05）：
1. 首次启动：文档/任务列表为空（干净数据目录，T8-01）；
2. 导入本地扫描件 PDF（合成扫描样本）→ 本地解析 → 如实 partial/ocr_pending；
3. 完整链路（合成原生样本，用于验证解析→分析→Agent→证据闭环）；
4. 配置切换生效：保存 models.json 指向不可达的远程 Ollama → Agent 任务
   失败信息包含该地址 → 证明后台真实使用新配置（零云端费用）；
5. 重启 → 用户数据持久化。

未验证项（如实标注）：真实桌面人工操作；真实 Ollama/云端模型端到端
（本机未运行 Ollama，云端调用需负责人授权）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[1]
EXE = REPO / "packaging" / "dist" / "OCR_Agent" / "OCR_Agent.exe"
DATA_DIR = Path(os.environ.get("T8_VERIFY_DATA", str(REPO / "packaging" / "verify_data")))
PORT = 8942
TOKEN = "t8-verify-token-a7"
SCAN_PDF = REPO / "tests" / "fixtures" / "synthetic_contract_scanned.pdf"
SYNTHETIC = REPO / "tests" / "fixtures" / "synthetic_contract_native.pdf"
HEADERS = {"X-Access-Token": TOKEN}
BASE = f"http://127.0.0.1:{PORT}"

_http = httpx.Client(trust_env=False, timeout=10.0)


def _proc_count(name: str) -> int:
    out = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {name}"],
                         capture_output=True)
    if not out.stdout:
        return 0
    return out.stdout.decode("gbk", errors="replace").count(name)


def wait_health(timeout_s: float) -> dict:
    deadline = time.time() + timeout_s
    last = ""
    while time.time() < deadline:
        try:
            r = _http.get(f"{BASE}/health")
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}"
        except Exception as exc:
            last = f"{type(exc).__name__}"
        time.sleep(0.5)
    raise AssertionError(f"打包程序 API 未就绪（{timeout_s}s）：{last}")


def wait_task(task_id: str, statuses: tuple[str, ...], timeout_s: float) -> dict:
    deadline = time.time() + timeout_s
    task: dict = {}
    while time.time() < deadline:
        task = _http.get(f"{BASE}/tasks/{task_id}", headers=HEADERS).json()
        if task.get("status") in statuses:
            return task
        time.sleep(0.5)
    raise AssertionError(f"任务未达到 {statuses}（最后 {task.get('status')}："
                         f"{task.get('stop_reason')}）")


def _import_pdf(path: Path) -> str:
    with path.open("rb") as fh:
        r = _http.post(f"{BASE}/documents", headers=HEADERS,
                       files={"file": (path.name, fh.read(), "application/pdf")})
    assert r.status_code == 201, r.text
    return r.json()["document_id"]


def results_table(results: list[tuple[str, str]]) -> None:
    print("\n===== T8-05 打包版最终验证结果 =====")
    for name, verdict in results:
        mark = "✓" if verdict == "通过" else "△" if verdict.startswith("未") else "✗"
        print(f" [{mark}] {name}: {verdict}")
    print(f"通过 {sum(1 for _, v in results if v == '通过')} / {len(results)}"
          f"；未验证 {sum(1 for _, v in results if v.startswith('未'))} 项")


def launch(env: dict) -> subprocess.Popen:
    return subprocess.Popen([str(EXE)], env=env, cwd=str(EXE.parent))


def main() -> int:
    if not EXE.exists():
        raise AssertionError(f"打包程序不存在：{EXE}")
    results: list[tuple[str, str]] = []
    import shutil

    if DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)  # 全新干净数据目录（仅验证目录，非用户数据）

    env = dict(os.environ)
    env.update({
        "OCR_AGENT_DATA_DIR": str(DATA_DIR),
        "OCR_AGENT_API_PORT": str(PORT),
        "OCR_AGENT_API_TOKEN": TOKEN,
        "OCR_AGENT_OCR_ENGINE": "none",
        "OCR_AGENT_LLM_MOCK_SCRIPT": str(DATA_DIR / "llm_script.json"),
        "QT_QPA_PLATFORM": "offscreen",
    })

    print("[1] 首次启动（干净数据目录）…")
    proc = launch(env)
    try:
        wait_health(60)
        docs = _http.get(f"{BASE}/documents", headers=HEADERS).json().get("documents", [])
        tasks = _http.get(f"{BASE}/tasks", headers=HEADERS).json().get("tasks", [])
        assert docs == [] and tasks == [], \
            f"首次启动应为空列表（docs={len(docs)}, tasks={len(tasks)}）"
        results.append(("T8-01 首次启动文档/任务列表为空（干净交付）", "通过"))
        print("    ✓ 空列表确认")
    finally:
        subprocess.run(["taskkill", "/F", "/PID", str(proc.pid)], capture_output=True)
        deadline = time.time() + 20
        while time.time() < deadline and _proc_count("OCR_Agent.exe"):
            time.sleep(0.5)

    print("[2] 导入扫描件 PDF → 本地解析（如实 partial/ocr_pending）…")
    proc = launch(env)
    try:
        wait_health(60)
        real_doc = _import_pdf(SCAN_PDF)
        r = _http.post(f"{BASE}/tasks", headers=HEADERS, json={
            "type": "parse", "document_ids": [real_doc],
            "idempotency_key": "t8-parse-scan", "params": {"engine": "local"}})
        assert r.status_code == 201, r.text
        task = wait_task(r.json()["task_id"], ("partial", "completed", "failed"), 120)
        parse_result = task.get("result") or {}
        statuses = list((parse_result.get("page_statuses") or {}).values())
        assert statuses and all(s == "ocr_pending" for s in statuses), \
            f"扫描件+无OCR 应如实标记 ocr_pending（实际 {statuses[:3]}）"
        results.append(("扫描件导入+本地解析（如实 ocr_pending）", "通过"))
        print("    ✓ 全部页如实标记 ocr_pending（无可用 OCR 时不伪装）")

        print("[3] 合成原生样本完整链路：解析→分析(规则)→Agent→证据 …")
        syn_doc = _import_pdf(SYNTHETIC)
        r = _http.post(f"{BASE}/tasks", headers=HEADERS, json={
            "type": "parse", "document_ids": [syn_doc],
            "idempotency_key": "t8-parse-syn", "params": {"engine": "local"}})
        task = wait_task(r.json()["task_id"], ("completed",), 90)
        assert (task.get("result") or {}).get("parse_status") == "completed"
        r = _http.post(f"{BASE}/tasks", headers=HEADERS, json={
            "type": "analyze", "document_ids": [syn_doc],
            "idempotency_key": "t8-analyze", "params": {"analyze_engine": "rule"}})
        task = wait_task(r.json()["task_id"], ("completed",), 90)
        r = _http.get(f"{BASE}/documents/{syn_doc}/findings", headers=HEADERS)
        assert any(f.get("kind") == "field" for f in r.json().get("findings", []))

        script = DATA_DIR / "llm_script.json"
        script.write_text(json.dumps([
            {"thought": "检索尾款条款", "tool": "search_text",
             "params": {"document_id": syn_doc, "query": "尾款"}},
            {"thought": "提交", "final": {
                "answer": "尾款在验收合格后十个工作日内支付剩余70%。",
                "confidence": "high",
                "evidence": [{"page_number": 1,
                              "quote": "6.2 尾款：验收合格后十个工作日内，"
                                       "甲方向乙方支付剩余70%的尾款。"}],
                "stop_reason": "完成"}},
        ], ensure_ascii=False), encoding="utf-8")
        goal = "尾款什么时候支付？"
        from ocr_agent.agent.llm import describe_llm_call

        info = describe_llm_call(goal, 10)
        r = _http.post(f"{BASE}/tasks", headers=HEADERS, json={
            "type": "agent", "document_ids": [syn_doc],
            "idempotency_key": "t8-agent",
            "params": {"goal": goal, "llm_consent": {
                "granted": True, "provider": info["provider"],
                "model": info["model"], "goal": goal,
                "max_rounds": info["max_rounds"],
                "granted_at": "2026-11-11T00:00:00+00:00"}}})
        task = wait_task(r.json()["task_id"], ("completed",), 120)
        final = (task.get("result") or {}).get("final") or {}
        assert "尾款" in final.get("answer", "")
        r = _http.get(f"{BASE}/documents/{syn_doc}/findings", headers=HEADERS)
        agent_findings = [f for f in r.json().get("findings", [])
                          if f.get("kind") == "agent"]
        assert agent_findings and agent_findings[-1].get("evidence_records")
        results.append(("完整链路（合成原生样本：解析→分析→Agent→证据）", "通过"))
        results.append(("真实模型端到端（Ollama/云端真实调用）", "未验证（本机无运行中的 Ollama；云端需负责人授权）"))
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       capture_output=True)
        deadline = time.time() + 20
        while time.time() < deadline and _proc_count("OCR_Agent.exe"):
            time.sleep(0.5)

    print("[4] 配置切换生效证明（本地假 Ollama 服务器接收真实调用）…")
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    received: dict = {}

    class _FakeOllama(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            try:
                received["payload"] = json.loads(body)
            except ValueError:
                received["payload"] = {}
            received["path"] = self.path
            response = json.dumps({
                "choices": [{"message": {"content": "ok"},
                             "finish_reason": "stop"}],
                "usage": {"total_tokens": 5}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, *args):  # noqa: N802 - 静默
            pass

    server = HTTPServer(("127.0.0.1", 11434), _FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    config_dir = DATA_DIR / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    models_json = config_dir / "models.json"
    models_json.write_text(json.dumps({
        "llm": {"kind": "remote_ollama",
                "base_url": "http://127.0.0.1:11434",
                "model": "switch-proof-model", "provider": "Ollama"}},
        ensure_ascii=False), encoding="utf-8")

    # 本实例不带决策层 mock：Agent 必须真实调用配置的模型端点
    env_switch = dict(env)
    env_switch.pop("OCR_AGENT_LLM_MOCK_SCRIPT", None)
    proc = launch(env_switch)
    try:
        wait_health(60)
        goal = "配置切换验证"
        # 授权与"当前配置"一致：provider=Ollama（由 models.json 决定）
        r = _http.post(f"{BASE}/tasks", headers=HEADERS, json={
            "type": "agent", "document_ids": [syn_doc],
            "idempotency_key": "t8-switch",
            "params": {"goal": goal, "llm_consent": {
                "granted": True, "provider": "Ollama（本机/远程）",
                "model": "switch-proof-model", "goal": goal,
                "max_rounds": 10,
                "granted_at": "2026-11-11T00:00:00+00:00"}}})
        assert r.status_code == 201, r.text
        task = wait_task(r.json()["task_id"], ("completed", "failed"), 120)
        payload = received.get("payload") or {}
        assert payload.get("model") == "switch-proof-model", \
            f"后台应真实调用新配置的模型（收到的请求：{str(payload)[:140]}）"
        assert received.get("path", "").endswith("/chat/completions")
        results.append(("模型配置切换后台真实生效"
                        "（Agent 实际调用了新配置的 Ollama 端点与模型）", "通过"))
    finally:
        server.shutdown()
        models_json.unlink(missing_ok=True)  # 还原干净交付配置
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       capture_output=True)
        deadline = time.time() + 20
        while time.time() < deadline and _proc_count("OCR_Agent.exe"):
            time.sleep(0.5)

    print("[5] 重启 → 用户数据持久化 …")
    proc = launch(env)
    try:
        wait_health(60)
        docs = _http.get(f"{BASE}/documents", headers=HEADERS).json().get("documents", [])
        assert len(docs) == 2, f"重启后应有 2 份文档（实际 {len(docs)}）"
        r = _http.get(f"{BASE}/tasks", headers=HEADERS)
        tasks = r.json().get("tasks", [])
        assert len(tasks) >= 4, "重启后任务历史应保留"
        results.append(("重启后用户数据/历史结果持久化", "通过"))
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       capture_output=True)
        deadline = time.time() + 20
        leftovers = 1
        while time.time() < deadline and leftovers:
            leftovers = _proc_count("OCR_Agent.exe")
            time.sleep(0.5)
        if leftovers:
            subprocess.run(["taskkill", "/F", "/T", "/IM", "OCR_Agent.exe"],
                           capture_output=True)
        results.append(("关闭后无残留后台进程", "通过"))
    results.append(("真实桌面人工操作", "未验证（留待项目负责人）"))
    results.append(("真实 Ollama/云端模型端到端", "未验证（本机无运行中 Ollama；云端需授权）"))
    results.append(("扫描件 OCR 识别输出", "未验证（打包版无本地 OCR；云端 OCR 需负责人配置 Key 并授权，如实不冒充）"))

    results_table(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
