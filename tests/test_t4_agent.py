"""任务包 4 测试：Agent 自主决策完善、证据校验、预算/取消控制。

原则与任务包 4 验收要求一致：
- 仅脚本化 LLM 决策层（ScriptLlm / OCR_AGENT_LLM_MOCK_SCRIPT），
  工具链路与证据校验一律真实执行；
- 覆盖：按问题聚焦的条款上下文工具、无效证据不能支撑确定性结论
  （降级 + 剔除 + 如实说明）、needs_human（纯扫描件）、连续失败熔断、
  模型调用期间取消（取消回调传入 LLM 且立即生效、取消不落任何结果）。
"""

from __future__ import annotations

import hashlib
import json

import pymupdf
import pytest

from conftest import NATIVE_PDF, SCANNED_PDF
from ocr_agent import config, db
from ocr_agent.agent.engine import AgentEngine
from ocr_agent.agent.llm import LlmError, LlmReply, describe_llm_call
from ocr_agent.agent.runner import run_agent_task
from ocr_agent.agent.tools import build_registry
from ocr_agent.parsing import parse_pdf


class ScriptLlm:
    """脚本化 LLM：按序返回预设决策并记录收到的消息（供自主性断言）。"""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.prompts: list[list[str]] = []
        self.index = 0

    def chat(self, messages: list[dict], **kwargs):
        self.prompts.append([str(m.get("content", "")) for m in messages])
        content = self.replies[min(self.index, len(self.replies) - 1)]
        self.index += 1
        return LlmReply(content=content, model="script", elapsed_s=0.0,
                        total_tokens=0)

    def close(self) -> None:
        pass


@pytest.fixture()
def conn_getter(data_env):
    return lambda: db.session(config.db_path())


@pytest.fixture()
def parsed_doc(data_env):
    """导入并真实解析合成原生 PDF，返回 (doc_id, run_id)。"""
    data = NATIVE_PDF.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    rel = f"documents/{sha}.pdf"
    target = config.data_dir() / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        page_count = pdf.page_count
    doc_id = "doc-t4-native"
    with db.session(config.db_path()) as conn:
        db.insert_document(conn, doc_id=doc_id, sha256=sha,
                           original_name=NATIVE_PDF.name, storage_rel_path=rel,
                           page_count=page_count, size_bytes=len(data))
    run = parse_pdf(doc_id)
    assert run.status == "completed"
    return doc_id, run.id


def _import_fixture(data_env, doc_id: str, path) -> str:
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    rel = f"documents/{sha}.pdf"
    target = config.data_dir() / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        page_count = pdf.page_count
    with db.session(config.db_path()) as conn:
        db.insert_document(conn, doc_id=doc_id, sha256=sha,
                           original_name=path.name, storage_rel_path=rel,
                           page_count=page_count, size_bytes=len(data))
    return doc_id


# ------------------------------------------------------- T4-02 条款上下文工具

def test_clause_context_focuses_on_question_topics(parsed_doc, conn_getter):
    """付款/跨条款问题：get_clause_context 只取命中主题的条款原文（含引用），
    绝不每次执行六主题完整分析。"""
    doc_id, _ = parsed_doc
    registry = build_registry(conn_getter, lambda r: r)
    call = registry.call("get_clause_context",
                         {"document_id": doc_id,
                          "focus": "尾款支付时间 违约责任"})
    assert call.ok, call.error
    result = call.result
    assert result["node_count"] >= 1
    assert len(result["topics_matched"]) <= 2, "只能聚焦问题命中的主题"
    assert any("付款" in title or "义务" in title
               for title in result["topics_matched"]), result["topics_matched"]
    texts = " ".join(node["text"] for node in result["nodes"])
    assert "尾款" in texts
    # 每个候选都带可核验的定位信息（node_id/页码/精度）
    for node in result["nodes"]:
        assert node["node_id"] and isinstance(node["page_number"], int)
        assert node["precision"] in ("exact", "block", "page_only")


def test_clause_context_honest_when_no_match(parsed_doc, conn_getter):
    """合同没有相关内容时如实返回空候选（不硬凑），提示换措辞。"""
    doc_id, _ = parsed_doc
    registry = build_registry(conn_getter, lambda r: r)
    call = registry.call("get_clause_context",
                         {"document_id": doc_id, "focus": "知识产权归属"})
    assert call.ok
    assert call.result["node_count"] == 0
    assert "未检索到" in call.result["note"]


def test_agent_uses_clause_context_for_cross_clause_question(parsed_doc,
                                                             conn_getter):
    """跨条款问题：Agent 调用条款上下文工具后，回传原文进入下一轮决策——
    后续行动受前一轮真实结果影响。"""
    doc_id, _ = parsed_doc
    script = [
        f'{{"thought":"查付款相关条款","tool":"get_clause_context",'
        f'"params":{{"document_id":"{doc_id}","focus":"尾款支付条件"}}}}',
        '{"thought":"已取得条款原文","final":{"answer":"尾款在验收合格后'
        '十个工作日内支付剩余70%","confidence":"high","evidence":'
        '[{"page_number":1,"quote":"6.2 尾款：验收合格后十个工作日内，'
        '甲方向乙方支付剩余70%的尾款。"}],"stop_reason":"完成"}}',
    ]
    llm = ScriptLlm(script)
    engine = AgentEngine(llm, build_registry(conn_getter, lambda r: r),
                         max_rounds=5, budget_s=120)
    result = engine.run("尾款什么时候付？有什么条件？", doc_id)
    assert result.status == "completed"
    # 第 2 轮决策提示包含条款上下文工具返回的真实条款原文
    assert any("6.2 尾款" in m for m in llm.prompts[1])


# ------------------------------------------- T4-03 最终答案证据校验（runner 级）

def _llm_consent(goal: str) -> dict:
    info = describe_llm_call(goal, config.agent_max_rounds())
    return {"granted": True, "provider": info["provider"],
            "model": info["model"], "goal": goal,
            "max_rounds": info["max_rounds"],
            "granted_at": "2026-11-10T00:00:00+00:00"}


def _write_mock_script(tmp_path, decisions: list[dict]) -> None:
    (tmp_path / "llm_script.json").write_text(
        json.dumps(decisions, ensure_ascii=False), encoding="utf-8")


def _agent_task(doc_id: str, goal: str) -> dict:
    return {"id": "task-t4-agent", "type": "agent",
            "document_ids": [doc_id],
            "params": {"goal": goal, "llm_consent": _llm_consent(goal)}}


def _agent_finding(doc_id: str) -> dict | None:
    with db.session(config.db_path()) as conn:
        rows = conn.execute(
            "SELECT * FROM findings WHERE document_id=? AND kind='agent' "
            "ORDER BY created_at DESC", (doc_id,)).fetchall()
        if not rows:
            return None
        row = dict(rows[0])
        row["evidence_records"] = [
            dict(e) for e in conn.execute(
                "SELECT * FROM evidence_records WHERE finding_id=? "
                "ORDER BY created_at", (row["id"],)).fetchall()]
        if row.get("payload"):
            row["payload"] = json.loads(row["payload"])
        return row


def test_runner_verified_evidence_binds_real_nodes(parsed_doc, data_env,
                                                   tmp_path, monkeypatch):
    """最终答案证据经程序校验：引文逐字定位 → 回绑真实 node_id 落库，
    任务 completed；未通过校验的证据被剔除并如实说明。"""
    doc_id, _ = parsed_doc
    _write_mock_script(tmp_path, [
        {"thought": "检索尾款条款", "tool": "search_text",
         "params": {"document_id": doc_id, "query": "尾款"}},
        {"thought": "提交", "final": {
            "answer": "尾款在验收合格后十个工作日内支付剩余70%。",
            "confidence": "high",
            "evidence": [
                # 模型没带 node_id：引文能在原文逐字找到 → 回绑真实节点
                {"page_number": 1,
                 "quote": "6.2 尾款：验收合格后十个工作日内，甲方向乙方支付剩余70%的尾款。"},
                # 编造引文：必须剔除并说明，不得当作证据
                {"page_number": 0,
                 "quote": "本合同根本不存在的虚构条款内容XYZ"},
            ],
            "stop_reason": "完成"}}])
    monkeypatch.setenv("OCR_AGENT_LLM_MOCK_SCRIPT",
                       str(tmp_path / "llm_script.json"))
    status, payload, stop = run_agent_task(_agent_task(doc_id, "尾款何时支付？"))
    assert status == "completed", stop
    assert payload["final"]["confidence"] == "high"
    assert payload["model_calls"] >= 2

    finding = _agent_finding(doc_id)
    assert finding is not None
    assert finding["semantic_status"] == "supported"
    evidence = finding["evidence_records"]
    assert len(evidence) == 1, "编造证据不得入库"
    assert evidence[0]["source_ids"] != [""], "必须回绑真实节点"
    assert evidence[0]["page_number"] == 1
    assert finding["payload"]["evidence_verified"] == 1
    assert finding["payload"]["evidence_total"] == 2
    assert any("未通过原文校验" in n for n in finding["payload"]["notes"])


def test_runner_partial_when_no_evidence_verifiable(parsed_doc, data_env,
                                                    tmp_path, monkeypatch):
    """无效证据不能支撑确定性结论：全部证据无法定位 → 答案降级 ambiguous、
    任务 partial（不给用户"看起来很确定"的假象）。"""
    doc_id, _ = parsed_doc
    _write_mock_script(tmp_path, [
        {"thought": "提交", "final": {
            "answer": "违约金为合同总价款的20%。",
            "confidence": "high",
            "evidence": [{"page_number": 0,
                          "quote": "合同中并不存在的违约金条款示例文本"}],
            "stop_reason": "完成"}}])
    monkeypatch.setenv("OCR_AGENT_LLM_MOCK_SCRIPT",
                       str(tmp_path / "llm_script.json"))
    status, payload, stop = run_agent_task(_agent_task(doc_id, "违约金是多少？"))
    assert status == "partial", stop
    finding = _agent_finding(doc_id)
    assert finding["semantic_status"] == "ambiguous"
    assert finding["evidence_records"] == []
    assert any("可靠性存疑" in n for n in finding["payload"]["notes"])


def test_runner_high_confidence_without_evidence_is_partial(parsed_doc,
                                                            data_env,
                                                            tmp_path,
                                                            monkeypatch):
    """高置信度但零证据：不允许——降级 ambiguous + partial。"""
    doc_id, _ = parsed_doc
    _write_mock_script(tmp_path, [
        {"thought": "直接回答", "final": {
            "answer": "合同总价款为壹拾万元整。",
            "confidence": "high", "evidence": [], "stop_reason": "完成"}}])
    monkeypatch.setenv("OCR_AGENT_LLM_MOCK_SCRIPT",
                       str(tmp_path / "llm_script.json"))
    status, _payload, _stop = run_agent_task(_agent_task(doc_id, "总价款多少？"))
    assert status == "partial"


def test_runner_low_confidence_honest_answer_completes(parsed_doc, data_env,
                                                       tmp_path, monkeypatch):
    """场景 C：合同没有约定时如实回答"无法确认"是诚实结论 → completed。"""
    doc_id, _ = parsed_doc
    _write_mock_script(tmp_path, [
        {"thought": "检索", "tool": "search_text",
         "params": {"document_id": doc_id, "query": "违约金"}},
        {"thought": "换条款上下文", "tool": "get_clause_context",
         "params": {"document_id": doc_id, "focus": "违约责任"}},
        {"thought": "确实没有约定", "final": {
            "answer": "合同文本中未找到违约金/违约责任的约定，无法确认。",
            "confidence": "low", "evidence": [],
            "stop_reason": "合同未约定，如实说明"}}])
    monkeypatch.setenv("OCR_AGENT_LLM_MOCK_SCRIPT",
                       str(tmp_path / "llm_script.json"))
    status, payload, _stop = run_agent_task(_agent_task(doc_id, "违约金是多少？"))
    assert status == "completed"
    finding = _agent_finding(doc_id)
    assert finding["semantic_status"] == "not_found"


# ------------------------------------------------ T4-04 needs_human / 预算 / 取消

def test_agent_key_resolves_provider_matching_credential(monkeypatch):
    """Agent 密钥必须与服务商匹配：讯飞端点用 spark 凭据（分析链路同源），
    硅基流动端点沿用既有密钥——修复"把 SiliconFlow 密钥发给讯飞 → 401"。"""
    from ocr_agent.agent import llm as agent_llm
    from ocr_agent.analysis import llm_extract

    # 讯飞星辰端点（项目默认）：spark 凭据优先，绝不回退到 SILICONFLOW_API_KEY
    monkeypatch.setenv("OCR_AGENT_LLM_BASE_URL",
                       "https://maas-api.cn-huabei-1.xf-yun.com/v2")
    for name in (llm_extract.ANALYSIS_KEY_ENVS
                 + ("SILICONFLOW_API_KEY", "OCR_AGENT_DEEPSEEK_API_KEY")):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        "ocr_agent.parsing.cloud.deepseek_ocr._cred_read",
        lambda target: ("spark-key-from-credman"
                        if target == llm_extract.SPARK_CREDENTIAL_TARGET else ""))
    assert agent_llm.resolve_agent_llm_key() == "spark-key-from-credman"

    # 硅基流动端点：沿用既有解析（环境变量密钥）
    monkeypatch.setenv("OCR_AGENT_LLM_BASE_URL", "https://api.siliconflow.cn/v1")
    monkeypatch.setenv("SILICONFLOW_API_KEY", "sf-key")
    assert agent_llm.resolve_agent_llm_key() == "sf-key"


def test_llm_auth_error_carries_credential_hint(monkeypatch):
    """401 的错误信息必须告诉用户应检查哪个凭据来源（而非笼统的网络错误）。"""
    from ocr_agent.agent import llm as agent_llm
    monkeypatch.setenv("OCR_AGENT_LLM_BASE_URL",
                       "https://maas-api.cn-huabei-1.xf-yun.com/v2")
    provider, hint = agent_llm.credential_hint()
    assert "讯飞" in provider
    assert "OcrAgent:spark_api_key" in hint
    # LlmError 从流式路径原样上抛，不被二次包装成 LLM_NETWORK
    exc = agent_llm.LlmError("LLM_AUTH", "认证失败")
    assert exc.code == "LLM_AUTH"


def test_runner_needs_human_on_scanned_document(data_env, tmp_path,
                                                monkeypatch):
    """纯扫描件：本地解析无文字 → needs_human，不空转、明确请人工云端解析。"""
    doc_id = _import_fixture(data_env, "doc-t4-scanned", SCANNED_PDF)
    _write_mock_script(tmp_path, [
        {"thought": "先解析", "tool": "run_parse",
         "params": {"document_id": doc_id, "engine": "local"}},
        # 若引擎未在 needs_human 停止，这里继续检索也必然为空
        {"thought": "检索", "tool": "search_text",
         "params": {"document_id": doc_id, "query": "总价款"}},
        {"thought": "回答", "final": {"answer": "无法确认", "confidence": "low",
                                      "evidence": [], "stop_reason": ""}}])
    monkeypatch.setenv("OCR_AGENT_LLM_MOCK_SCRIPT",
                       str(tmp_path / "llm_script.json"))
    status, payload, stop = run_agent_task(_agent_task(doc_id, "合同金额是多少？"))
    assert status == "needs_human", stop
    assert "云端" in (stop or "") and "扫描件" in (stop or "")
    assert payload["final"] is None
    assert _agent_finding(doc_id) is None, "needs_human 不落答案"


def test_engine_stops_after_consecutive_tool_failures(parsed_doc, conn_getter):
    """连续工具失败达到上限即熔断（不烧满轮数），如实说明原因。"""
    doc_id, _ = parsed_doc
    script = [f'{{"thought":"r{i}","tool":"no_such_tool","params":{{}}}}'
              for i in range(8)]
    engine = AgentEngine(ScriptLlm(script),
                         build_registry(conn_getter, lambda r: r),
                         max_rounds=8, budget_s=120,
                         max_consecutive_failures=3)
    result = engine.run("熔断测试", doc_id)
    assert result.status == "failed"
    assert result.final is None
    assert result.rounds_used == 3, "第 3 次连续失败后下一轮前熔断"
    assert "连续 3 次" in result.stop_reason


class CancelAwareLlm:
    """决策层替身：等待期间轮询 cancel_check，取消即抛 LLM_CANCELLED。
    用于验证引擎把取消回调传入模型调用且取消立即生效。"""

    def __init__(self) -> None:
        self.chat_calls = 0

    def chat(self, messages, cancel_check=None, stream=False):
        self.chat_calls += 1
        assert cancel_check is not None, "引擎必须把取消回调传入模型调用"
        import time
        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline:
            if cancel_check():
                raise LlmError("LLM_CANCELLED", "用户取消，已中断模型请求")
            time.sleep(0.02)
        return LlmReply(content='{"thought":"t","final":{"answer":"a",'
                                '"confidence":"low"}}',
                        model="script", elapsed_s=0.0, total_tokens=0)

    def close(self) -> None:
        pass


def test_engine_cancel_during_llm_call(parsed_doc, conn_getter):
    """模型调用等待期间取消：立即停止、状态 cancelled（不是 failed）。"""
    doc_id, _ = parsed_doc
    flipped = {"done": False}

    def cancel_check() -> bool:
        if not flipped["done"]:
            flipped["done"] = True
            return False
        return True

    llm = CancelAwareLlm()
    engine = AgentEngine(llm, build_registry(conn_getter, lambda r: r),
                         max_rounds=5, budget_s=120, cancel_check=cancel_check)
    result = engine.run("取消测试", doc_id)
    assert llm.chat_calls == 1
    assert result.status == "cancelled"
    assert result.stop_reason == "用户取消"
    assert result.final is None


def test_runner_cancelled_saves_nothing(data_env, tmp_path, monkeypatch):
    """取消后不继续执行、不落任何结果（迟到结果不得覆盖取消状态）。"""
    doc_id = _import_fixture(data_env, "doc-t4-cancel", NATIVE_PDF)
    _write_mock_script(tmp_path, [
        {"thought": "检索", "tool": "search_text",
         "params": {"document_id": doc_id, "query": "总价款"}},
        {"thought": "提交", "final": {"answer": "壹拾万元整", "confidence": "high",
                                      "evidence": [], "stop_reason": ""}}])
    monkeypatch.setenv("OCR_AGENT_LLM_MOCK_SCRIPT",
                       str(tmp_path / "llm_script.json"))
    task = _agent_task(doc_id, "总价款多少？")
    status, payload, stop = run_agent_task(task, cancel_check=lambda: True)
    assert status == "cancelled"
    assert payload["finding_id"] is None
    assert payload["final"] is None
    assert _agent_finding(doc_id) is None
