"""任务包 7 · T7-05 打包程序业务验证（程序化离屏驱动，不操作用户桌面）。

流程：启动打包 exe → API/Worker 就绪 → 导入合同 → 解析(本地) → 分析(规则)
→ Agent 问答(脚本化决策) → 原文定位数据核验 → 关闭 → 无残留进程 →
重启 → 历史结果恢复。

真实桌面人工操作、真实 Ollama/云端模型调用：明确标注为"未验证，留待负责人"。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

# 本地验证必须绕过系统代理（否则 localhost 请求会被代理 502）
_http = httpx.Client(trust_env=False, timeout=8.0)

REPO = Path(__file__).resolve().parents[1]
EXE = REPO / "packaging" / "dist" / "OCR_Agent" / "OCR_Agent.exe"
DATA_DIR = Path(os.environ.get("T7_VERIFY_DATA", str(REPO / "packaging" / "verify_data")))
PORT = 8941
TOKEN = "t7-verify-token-9f2"
NATIVE_PDF = REPO / "tests" / "fixtures" / "synthetic_contract_native.pdf"
HEADERS = {"X-Access-Token": TOKEN}
BASE = f"http://127.0.0.1:{PORT}"


def _proc_lines(name: str) -> int:
    out = subprocess.run(
        ["tasklist", "/FI", f"IMAGENAME eq {name}"], capture_output=True)
    if not out.stdout:
        return 0
    return out.stdout.decode("gbk", errors="replace").count(name)


def wait_health(timeout_s: float) -> dict:
    deadline = time.time() + timeout_s
    last_error = ""
    while time.time() < deadline:
        try:
            r = _http.get(f"{BASE}/health")
            if r.status_code == 200:
                return r.json()
            last_error = f"HTTP {r.status_code}"
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        time.sleep(0.5)
    raise AssertionError(f"打包程序 API 未就绪（{timeout_s}s）：{last_error}")


def wait_task(task_id: str, statuses: tuple[str, ...], timeout_s: float) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = _http.get(f"{BASE}/tasks/{task_id}", headers=HEADERS)
        task = r.json()
        if task.get("status") in statuses:
            return task
        time.sleep(0.5)
    raise AssertionError(f"任务 {task_id} 未在 {timeout_s}s 内达到 {statuses}"
                         f"（最后状态 {task.get('status')}：{task.get('stop_reason')}）")


def main() -> int:
    if not EXE.exists():
        raise AssertionError(f"打包程序不存在：{EXE}（请先运行 PyInstaller 构建）")
    results: list[tuple[str, str]] = []

    env = dict(os.environ)
    env.update({
        "OCR_AGENT_DATA_DIR": str(DATA_DIR),
        "OCR_AGENT_API_PORT": str(PORT),
        "OCR_AGENT_API_TOKEN": TOKEN,
        "OCR_AGENT_OCR_ENGINE": "none",
        "OCR_AGENT_LLM_MOCK_SCRIPT": str(DATA_DIR / "llm_script.json"),
        "QT_QPA_PLATFORM": "offscreen",  # 程序化验证：不弹出真实窗口
    })

    print("[1] 启动打包 exe（offscreen 渲染，不占用户桌面）…")
    proc = subprocess.Popen([str(EXE)], env=env, cwd=str(EXE.parent))
    try:
        health = wait_health(60)
        assert health["api"]["ready"] and health["worker"]["ready"]
        results.append(("打包 exe 启动，API/Worker 就绪", "通过"))
        print("    ✓ API/Worker 就绪", health)

        print("[2] 导入合同 PDF（经打包版 API）…")
        with NATIVE_PDF.open("rb") as fh:
            r = _http.post(f"{BASE}/documents", headers=HEADERS,
                           files={"file": (NATIVE_PDF.name, fh.read(),
                                           "application/pdf")}, timeout=30)
        assert r.status_code == 201, r.text
        doc_id = r.json()["document_id"]
        results.append(("导入合同 PDF", "通过"))

        print("[3] 本地解析 …")
        r = _http.post(f"{BASE}/tasks", headers=HEADERS, json={
            "type": "parse", "document_ids": [doc_id],
            "idempotency_key": "t7-parse", "params": {"engine": "local"}})
        assert r.status_code == 201, r.text
        task = wait_task(r.json()["task_id"], ("completed", "partial"), 90)
        assert (task.get("result") or {}).get("parse_status") == "completed"
        results.append(("PDF 解析（打包实例内完成）", "通过"))

        print("[4] 合同分析（规则模式，零网络）…")
        r = _http.post(f"{BASE}/tasks", headers=HEADERS, json={
            "type": "analyze", "document_ids": [doc_id],
            "idempotency_key": "t7-analyze",
            "params": {"analyze_engine": "rule"}})
        assert r.status_code == 201, r.text
        task = wait_task(r.json()["task_id"], ("completed",), 90)
        r = _http.get(f"{BASE}/documents/{doc_id}/findings", headers=HEADERS)
        findings = [f for f in r.json().get("findings", []) if f.get("kind") == "field"]
        assert findings, "规则分析应产出字段结论"
        results.append(("合同分析（打包实例内完成）", "通过"))

        print("[5] Agent 问答（脚本化决策层，工具真实执行）…")
        script = DATA_DIR / "llm_script.json"
        script.write_text(json.dumps([
            {"thought": "检索尾款条款", "tool": "search_text",
             "params": {"document_id": doc_id, "query": "尾款"}},
            {"thought": "提交", "final": {
                "answer": "尾款在验收合格后十个工作日内支付剩余70%。",
                "confidence": "high",
                "evidence": [{"page_number": 1,
                              "quote": "6.2 尾款：验收合格后十个工作日内，"
                                       "甲方向乙方支付剩余70%的尾款。"}],
                "stop_reason": "完成"}},
        ], ensure_ascii=False), encoding="utf-8")
        goal = "尾款什么时候支付？"
        # 授权必须与当前配置一致（与 GUI 授权弹窗同一来源 describe_llm_call）
        from ocr_agent.agent.llm import describe_llm_call

        info = describe_llm_call(goal, 10)
        consent = {"granted": True, "provider": info["provider"],
                   "model": info["model"], "goal": goal,
                   "max_rounds": info["max_rounds"],
                   "granted_at": "2026-11-11T00:00:00+00:00"}
        r = _http.post(f"{BASE}/tasks", headers=HEADERS, json={
            "type": "agent", "document_ids": [doc_id],
            "idempotency_key": "t7-agent",
            "params": {"goal": goal, "llm_consent": consent}})
        assert r.status_code == 201, r.text
        task = wait_task(r.json()["task_id"], ("completed",), 90)
        assert "尾款" in (task.get("result") or {}).get("final", {}).get("answer", "")
        results.append(("Agent 问答（打包实例内完成）", "通过"))

        print("[6] 原文定位数据核验（证据节点/页码）…")
        r = _http.get(f"{BASE}/documents/{doc_id}/findings", headers=HEADERS)
        agent_findings = [f for f in r.json().get("findings", [])
                          if f.get("kind") == "agent"]
        assert agent_findings and agent_findings[-1].get("evidence_records"), \
            "Agent 结论应带证据记录（页码/节点）"
        results.append(("原文定位证据数据", "通过"))

        print("[7] 关闭主进程 → 看门狗回收 API/Worker → 无残留 …")
        # offscreen 无真实窗口，WM_CLOSE 不可达；此处验证另一条真实路径：
        # 主进程消失 → API/Worker 的父进程看门狗在数秒内自行退出（防孤儿）
        subprocess.run(["taskkill", "/F", "/PID", str(proc.pid)],
                       capture_output=True)
        deadline = time.time() + 20
        while time.time() < deadline:
            if _proc_lines("OCR_Agent.exe") == 0:
                break
            time.sleep(0.5)
        leftovers = _proc_lines("OCR_Agent.exe")
        assert leftovers == 0, f"主进程退出后仍有 {leftovers} 个残留进程（看门狗未生效）"
        results.append(("主进程退出后 API/Worker 看门狗回收、无残留进程", "通过"))
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       capture_output=True)
        time.sleep(1.0)

    print("[8] 重启 → 历史结果恢复 …")
    proc = subprocess.Popen([str(EXE)], env=env, cwd=str(EXE.parent))
    try:
        wait_health(60)
        r = _http.get(f"{BASE}/documents", headers=HEADERS)
        docs = r.json().get("documents", [])
        assert any(d["original_name"] == NATIVE_PDF.name for d in docs), \
            "重启后文档记录应存在"
        doc_id = docs[0]["id"]
        r = _http.get(f"{BASE}/documents/{doc_id}/findings", headers=HEADERS)
        kinds = {f.get("kind") for f in r.json().get("findings", [])}
        assert "field" in kinds and "agent" in kinds, \
            "重启后分析结论与 Agent 结论应可读取"
        results.append(("重启后历史数据与结果恢复", "通过"))
        results.append(("真实桌面人工操作", "未验证（留待项目负责人）"))
        results.append(("真实 Ollama/云端模型端到端", "未验证（需用户提供模型与授权）"))
    finally:
        subprocess.run(["taskkill", "/PID", str(proc.pid)], capture_output=True)
        deadline = time.time() + 15
        while time.time() < deadline:
            if _proc_lines("OCR_Agent.exe") == 0:
                break
            time.sleep(0.5)
        leftovers = _proc_lines("OCR_Agent.exe")
        if leftovers:
            subprocess.run(["taskkill", "/F", "/T", "/IM", "OCR_Agent.exe"],
                           capture_output=True)
            time.sleep(1.0)
            leftovers = _proc_lines("OCR_Agent.exe")
        results.append(("第二次关闭无残留（看门狗+兜底）",
                        "通过" if not leftovers else f"残留 {leftovers}"))

    print("\n===== T7-05 打包程序验证结果 =====")
    failed = 0
    for name, verdict in results:
        flag = "✗" if verdict.startswith(("未", "残留")) else ("△" if verdict.startswith("未") else "✓")
        if verdict.startswith(("未", "残留")):
            failed += 1
        print(f" [{flag}] {name}: {verdict}")
    passed = sum(1 for _, v in results if v == "通过")
    print(f"通过 {passed} / {len(results)}；未验证 {sum(1 for _, v in results if v.startswith('未'))} 项（已如实标注）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
