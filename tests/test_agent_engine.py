"""阶段 4 测试：单 Agent 自主工具调用。

原则：
- 仅脚本化 LLM 决策层（ScriptedLlm / OCR_AGENT_LLM_MOCK_SCRIPT），
  工具链路一律真实执行（FTS/IR/解析/QA/落库全部真实）；
- 每个场景断言"后续行动受前一轮真实工具结果影响"：检查引擎回传给
  LLM 的消息中包含上一轮工具的真实结果内容，并检查步骤记录。
"""

from __future__ import annotations

import hashlib

import pymupdf
import pytest

from conftest import NATIVE_PDF
from ocr_agent import config, db
from ocr_agent.agent.engine import AgentEngine
from ocr_agent.agent.llm import LlmClient, LlmError, parse_decision
from ocr_agent.agent.tools import ToolRegistry, ToolSpec, build_registry
from ocr_agent.parsing import parse_pdf


class ScriptLlm:
    """脚本化 LLM 客户端：chat() 返回下一条预设决策，并记录消息历史供断言。"""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.prompts: list[list[str]] = []
        self.index = 0

    def chat(self, messages: list[dict], **kwargs):
        self.prompts.append([str(m.get("content", "")) for m in messages])
        content = self.replies[min(self.index, len(self.replies) - 1)]
        self.index += 1
        from ocr_agent.agent.llm import LlmReply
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
    doc_id = "doc-agent-test1"
    with db.session(config.db_path()) as conn:
        db.insert_document(conn, doc_id=doc_id, sha256=sha,
                           original_name=NATIVE_PDF.name, storage_rel_path=rel,
                           page_count=page_count, size_bytes=len(data))
    run = parse_pdf(doc_id)
    assert run.status == "completed"
    return doc_id, run.id


def _import_unparsed(data_env, doc_id: str) -> str:
    data = NATIVE_PDF.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    rel = f"documents/{sha}.pdf"
    target = config.data_dir() / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        page_count = pdf.page_count
    with db.session(config.db_path()) as conn:
        db.insert_document(conn, doc_id=doc_id, sha256=sha,
                           original_name=NATIVE_PDF.name, storage_rel_path=rel,
                           page_count=page_count, size_bytes=len(data))
    return doc_id


# ------------------------------------------------------------------ 场景 1

def test_agent_normal_flow_with_real_tools(parsed_doc, conn_getter):
    """正常场景：查状态→真实检索→带证据提交；回传内容证明使用了真实结果。"""
    doc_id, _ = parsed_doc
    script = [
        f'{{"thought":"先确认文档与解析状态","tool":"get_document_info",'
        f'"params":{{"document_id":"{doc_id}"}}}}',
        f'{{"thought":"检索总价款条款","tool":"search_text",'
        f'"params":{{"document_id":"{doc_id}","query":"总价款"}}}}',
        '{"thought":"已获得充分证据","final":{"answer":"人民币壹拾万元整'
        '（￥100,000.00）","confidence":"high","evidence":[{"page_number":0,'
        '"quote":"本合同总价款为人民币壹拾万元整"}],"stop_reason":"完成"}}',
    ]
    llm = ScriptLlm(script)
    engine = AgentEngine(llm, build_registry(conn_getter, lambda r: r),
                         max_rounds=6, budget_s=120)
    result = engine.run("合同总价款是多少？", doc_id)

    assert result.status == "completed"
    assert result.final.answer == "人民币壹拾万元整（￥100,000.00）"
    assert result.final.confidence == "high"
    assert [s.tool for s in result.steps] == [
        "get_document_info", "search_text", "final"]

    # 自主性证据：第 2 轮决策提示包含第 1 轮真实工具结果（page_count 来自 DB）
    assert any('"page_count": 2' in m for m in llm.prompts[1])
    # 第 3 轮（final 决策）提示包含真实检索命中的原文片段
    assert any("壹拾万元整" in m for m in llm.prompts[2])


# ------------------------------------------------------------------ 场景 2

def test_agent_parse_required_flow(data_env, conn_getter):
    """缺少解析场景：检索为空→查状态发现未解析→真实执行解析→再检索命中。"""
    doc_id = _import_unparsed(data_env, "doc-agent-unparsed")
    script = [
        f'{{"thought":"直接检索试试","tool":"search_text",'
        f'"params":{{"document_id":"{doc_id}","query":"总价款"}}}}',
        f'{{"thought":"检索为空，查文档状态","tool":"get_document_info",'
        f'"params":{{"document_id":"{doc_id}"}}}}',
        f'{{"thought":"文档未解析，先执行本地解析","tool":"run_parse",'
        f'"params":{{"document_id":"{doc_id}","engine":"local"}}}}',
        f'{{"thought":"解析完成，重新检索","tool":"search_text",'
        f'"params":{{"document_id":"{doc_id}","query":"总价款"}}}}',
        '{"thought":"证据充分","final":{"answer":"合同总价款为人民币壹拾万元整'
        '（￥100,000.00）","confidence":"high","evidence":[{"page_number":0,'
        '"quote":"本合同总价款为人民币壹拾万元整"}],"stop_reason":"完成"}}',
    ]
    llm = ScriptLlm(script)
    engine = AgentEngine(llm, build_registry(conn_getter, lambda r: r),
                         max_rounds=8, budget_s=180)
    result = engine.run("合同总价款是多少？", doc_id)

    assert result.status == "completed"
    assert [s.tool for s in result.steps] == [
        "search_text", "get_document_info", "run_parse", "search_text", "final"]
    # 第一轮检索确实为空（真实无索引）
    assert '"hit_count": 0' in result.steps[0].result_summary
    # 解析真实执行：DB 出现带 IR 的 parse_run
    with db.session(config.db_path()) as conn:
        runs = conn.execute(
            "SELECT COUNT(*) AS c FROM parse_runs WHERE document_id=? "
            "AND ir_artifact IS NOT NULL", (doc_id,)).fetchone()
    assert runs["c"] >= 1
    # 第四轮检索真实命中
    assert '"hit_count": 1' in result.steps[3].result_summary or \
           '"hit_count": 2' in result.steps[3].result_summary
    assert '"hit_count": 0' not in result.steps[3].result_summary


# ------------------------------------------------------------------ 场景 3

def test_agent_search_failure_then_adjust(parsed_doc, conn_getter):
    """检索失败场景：无结果→更换关键词→命中→提交。"""
    doc_id, _ = parsed_doc
    script = [
        f'{{"thought":"用不存在的词检索","tool":"search_text",'
        f'"params":{{"document_id":"{doc_id}","query":"完全不存在的词组"}}}}',
        f'{{"thought":"换用文中措辞","tool":"search_text",'
        f'"params":{{"document_id":"{doc_id}","query":"尾款"}}}}',
        '{"thought":"命中尾款条款","final":{"answer":"尾款在验收合格后十个'
        '工作日内支付剩余70%","confidence":"high","evidence":'
        '[{"page_number":1,"quote":"6.2 尾款：验收合格后十个工作日内"}],'
        '"stop_reason":"完成"}}',
    ]
    llm = ScriptLlm(script)
    engine = AgentEngine(llm, build_registry(conn_getter, lambda r: r),
                         max_rounds=6, budget_s=120)
    result = engine.run("尾款何时支付？", doc_id)

    assert result.status == "completed"
    assert len(result.steps) == 3
    assert '"hit_count": 0' in result.steps[0].result_summary
    assert '"hit_count": 0' not in result.steps[1].result_summary
    assert result.final.evidence[0]["page_number"] == 1


# ------------------------------------------------------------------ 场景 4

def test_agent_insufficient_evidence_stops_honestly(parsed_doc, conn_getter):
    """证据不足场景：检索与问答均无果→low 置信度如实提交，不编造。"""
    doc_id, _ = parsed_doc
    script = [
        f'{{"thought":"检索违约金条款","tool":"search_text",'
        f'"params":{{"document_id":"{doc_id}","query":"违约金"}}}}',
        f'{{"thought":"换问答引擎确认","tool":"answer_question",'
        f'"params":{{"document_id":"{doc_id}","question":"合同违约金是多少？"}}}}',
        '{"thought":"合同中确无违约金内容","final":{"answer":"无法从合同文本'
        '中确定违约金条款：全文未包含违约金相关内容","confidence":"low",'
        '"evidence":[],"stop_reason":"证据不足，如实说明"}}',
    ]
    llm = ScriptLlm(script)
    engine = AgentEngine(llm, build_registry(conn_getter, lambda r: r),
                         max_rounds=6, budget_s=120)
    result = engine.run("合同违约金是多少？", doc_id)

    assert result.status == "completed"
    assert result.final.confidence == "low"
    assert result.final.evidence == []
    assert "无法" in result.final.answer
    assert result.final.stop_reason


# ------------------------------------------------------------------ 单元

def test_registry_rejects_unknown_and_invalid_tools(conn_getter):
    registry = build_registry(conn_getter, lambda r: r)
    call = registry.call("no_such_tool", {})
    assert not call.ok and "UNKNOWN_TOOL" in call.error
    call = registry.call("search_text", {"query": "x"})
    assert not call.ok and "INVALID_PARAMS" in call.error
    call = registry.call("search_text",
                         {"document_id": "d", "query": "x", "limit": 100})
    assert not call.ok and "INVALID_PARAMS" in call.error
    call = registry.call("search_text",
                         {"document_id": "d", "query": "x", "limit": "many"})
    assert not call.ok and "INVALID_PARAMS" in call.error


def test_registry_blocks_repeated_and_over_limit_calls(conn_getter):
    spec = ToolSpec(name="dummy", description="d",
                    params={"k": {"type": "string"}}, max_calls=2,
                    fn=lambda **params: {"ok": True})
    registry = ToolRegistry([spec])
    first = registry.call("dummy", {})
    assert first.ok
    repeat = registry.call("dummy", {})
    assert not repeat.ok and "REPEATED_CALL" in repeat.error
    # 不同参数可再次调用（计数 2/2），之后达到 max_calls 被限流
    second = registry.call("dummy", {"k": "v2"})
    assert second.ok
    third = registry.call("dummy", {"k": "v3"})
    assert not third.ok and "CALL_LIMIT" in third.error


def test_run_parse_tool_forbids_cloud_engines(parsed_doc, conn_getter):
    doc_id, _ = parsed_doc
    registry = build_registry(conn_getter, lambda r: r)
    call = registry.call("run_parse",
                         {"document_id": doc_id, "engine": "deepseek"})
    assert not call.ok and "ENGINE_FORBIDDEN" in call.error
    # T1-03：已有本地解析结果时拒绝重复解析（与 API 提交守卫一致），
    # 错误指引 Agent 改用检索/抽取工具利用已有结果
    call = registry.call("run_parse",
                         {"document_id": doc_id, "engine": "local"})
    assert not call.ok and "PARSE_ALREADY_DONE" in call.error, call.error


def test_parse_decision_accepts_and_rejects():
    data = parse_decision('{"thought":"t","tool":"search_text","params":{}}')
    assert data["tool"] == "search_text"
    fenced = parse_decision('```json\n{"thought":"t","final":{"answer":"a"}}\n```')
    assert fenced["final"]["answer"] == "a"
    with pytest.raises(LlmError):
        parse_decision("这不是 JSON")
    with pytest.raises(LlmError):
        parse_decision('{"thought":"t"}')  # 无 tool 也无 final
    with pytest.raises(LlmError):
        parse_decision('{"thought":"t","final":{"answer":""}}')


def test_engine_round_limit_and_budget(parsed_doc, conn_getter):
    doc_id, _ = parsed_doc
    # 轮数上限：不同关键词的循环检索（避免重复拦截），3 轮强制停止
    script = [f'{{"thought":"r{i}","tool":"search_text","params":'
              f'{{"document_id":"{doc_id}","query":"词{i}"}}}}' for i in range(5)]
    engine = AgentEngine(ScriptLlm(script),
                         build_registry(conn_getter, lambda r: r),
                         max_rounds=3, budget_s=120)
    result = engine.run("无限检索测试", doc_id)
    assert result.status == "failed"
    assert result.final is None
    assert "最大轮数" in result.stop_reason
    assert result.rounds_used == 3

    # 时间预算：预算为 0 → 立即停止
    engine2 = AgentEngine(ScriptLlm(script),
                          build_registry(conn_getter, lambda r: r),
                          max_rounds=5, budget_s=0.0)
    result2 = engine2.run("预算测试", doc_id)
    assert "时间预算" in result2.stop_reason


def test_engine_user_cancel(parsed_doc, conn_getter):
    doc_id, _ = parsed_doc
    script = [
        f'{{"thought":"查询","tool":"get_document_info",'
        f'"params":{{"document_id":"{doc_id}"}}}}',
        f'{{"thought":"查询","tool":"get_document_info",'
        f'"params":{{"document_id":"{doc_id}"}}}}',
    ]
    flipped = {"done": False}

    def cancel_check() -> bool:
        if not flipped["done"]:
            flipped["done"] = True
            return False
        return True

    engine = AgentEngine(ScriptLlm(script),
                         build_registry(conn_getter, lambda r: r),
                         max_rounds=5, budget_s=120, cancel_check=cancel_check)
    result = engine.run("取消测试", doc_id)
    assert result.status == "cancelled"
    assert result.stop_reason == "用户取消"

def test_analyze_requires_parsed_document(data_env):
    """未解析的文档执行分析：如实失败并提示先解析（不再自动重新解析）。"""
    doc_id = _import_unparsed(data_env, "doc-agent-noparse")
    from ocr_agent.worker import __main__ as worker_mod
    status, result, stop = worker_mod._run_analyze_task({
        "id": "task-test-analyze",
        "type": "analyze",
        "document_ids": [doc_id], "params": None})
    assert status == "failed"
    assert "请先执行" in (stop or "")
    assert result is None

