"""任务包3 · T3-02：全合同条款索引、候选检索与上下文分组（纯离线）。

职责边界：
- **不是抽取器**：这里只负责"把整份合同的哪些原文片段交给规则/模型看"，
  不产出字段结论；关键词命中不能直接当作结果；
- **必须覆盖全文**：索引遍历当前 ParseRun 的全部 IR 节点，不截取文档前部；
- 上下文组织：候选节点 + 相邻节点 + 被显式引用的条款标题节点（"见第 X 条"），
  再按主题分组、受字符预算约束，避免一次性把 44 页塞进一次调用。

术语表只收录通用合同异名（甲方/发包人/买方…），不含任何具体公司名或页码。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# 条款结构识别（通用编号形态，不针对某份合同）


_HEADING_PATTERNS = [
    re.compile(r"^第\s*[一二三四五六七八九十百零〇\d]+\s*[条章节款项]"),
    re.compile(r"^[一二三四五六七八九十]+\s*[、.．]"),
    re.compile(r"^[（(]\s*[一二三四五六七八九十\d]+\s*[）)]"),
    re.compile(r"^\d+(?:\.\d+){0,3}[\s、.．]"),
]
_REFERENCE_RE = re.compile(r"第\s*[一二三四五六七八九十百零〇\d]+\s*条")
_CLAUSE_NO_RE = re.compile(r"^第\s*([一二三四五六七八九十百零〇\d]+)\s*条")


def looks_like_heading(text: str) -> bool:
    sample = (text or "").strip()[:40]
    if not sample:
        return False
    if len(sample) > 30:  # 标题一般较短
        return False
    return any(pattern.match(sample) for pattern in _HEADING_PATTERNS)


def extract_references(text: str) -> list[str]:
    """原文中的条款引用（去重保序）。"""
    seen: list[str] = []
    for match in _REFERENCE_RE.finditer(text or ""):
        ref = re.sub(r"\s+", "", match.group(0))
        if ref not in seen:
            seen.append(ref)
    return seen


# ---------------------------------------------------------------------------
# 主题定义（字段/主题驱动的候选分组）


@dataclass
class Topic:
    key: str
    title: str
    terms: list[str]
    max_nodes: int = 24
    neighbor_window: int = 1


DEFAULT_TOPICS: list[Topic] = [
    Topic("title", "合同名称与编号", [
        "合同名称", "合同编号", "项目名称", "协议书", "施工合同", "采购合同",
        "服务合同", "租赁合同"], max_nodes=8, neighbor_window=0),
    Topic("parties", "合同当事人与角色", [
        "甲方", "乙方", "丙方", "发包人", "承包人", "买方", "卖方", "供方",
        "需方", "委托方", "受托方", "出租方", "承租方", "出卖人", "买受人",
        "建设单位", "施工单位", "供应商", "采购人", "全称", "单位名称"]),
    Topic("amount", "合同金额与价款", [
        "合同价款", "合同金额", "合同总额", "总价款", "总金额", "价款",
        "金额", "总价", "货款", "租金", "费用", "人民币", "￥", "元整",
        "含税", "税率", "增值税"]),
    Topic("payment", "付款安排", [
        "付款", "支付", "结算", "预付", "进度款", "尾款", "质保金",
        "保证金", "履约保证金", "发票", "账户", "转账"]),
    Topic("time", "期限与生效", [
        "工期", "履行期限", "服务期限", "租赁期限", "签订日期", "签署日期",
        "生效", "开工", "竣工", "交付", "验收合格后"]),
    Topic("obligation", "义务、验收与违约", [
        "验收", "违约", "赔偿", "解除", "终止", "保密", "质量", "保修",
        "质保", "责任", "通知"]),
]

# 同一节点最多保留的字符数（超长节点截断并标记）
MAX_NODE_CHARS = 1200
# 默认单主题字符预算与全文档候选字符上限
DEFAULT_TOPIC_CHARS = 6000
DEFAULT_TOTAL_CHARS = 24000


@dataclass
class IndexedNode:
    node_id: str
    page: int
    text: str
    type: str = "paragraph"
    precision: str = "page_only"
    order: int = 0
    is_heading: bool = False
    truncated: bool = False


@dataclass
class CandidateGroup:
    topic: str
    title: str
    nodes: list[IndexedNode] = field(default_factory=list)
    chars: int = 0
    truncated: bool = False
    dropped_nodes: int = 0

    def prompt_block(self) -> str:
        lines = []
        for node in self.nodes:
            flag = " [截断]" if node.truncated else ""
            lines.append(f"[{node.node_id}] 第{node.page + 1}页{flag}\n{node.text}")
        return "\n\n".join(lines)


def build_index_from_nodes(document_id: str, parse_run_id: str,
                           nodes: list[dict]) -> "ClauseIndex":
    """从 IR 节点构造全文索引（Worker/引擎/测试共用入口）。"""
    return ClauseIndex(document_id, parse_run_id, nodes)


class ClauseIndex:
    """当前 ParseRun 的全合同节点索引（只读，供候选检索与证据校验共用）。"""

    def __init__(self, document_id: str, parse_run_id: str,
                 nodes: list[dict]) -> None:
        self.document_id = document_id
        self.parse_run_id = parse_run_id
        self.nodes: list[IndexedNode] = []
        for order, raw in enumerate(nodes):
            text = (raw.get("text") or "").strip()
            if not text:
                continue
            self.nodes.append(IndexedNode(
                node_id=str(raw.get("id") or raw.get("node_id") or ""),
                page=int(raw.get("page") or 0),
                text=text,
                type=str(raw.get("type") or "paragraph"),
                precision=str(raw.get("precision") or "page_only"),
                order=order,
                is_heading=looks_like_heading(text),
            ))
        self._by_id = {node.node_id: node for node in self.nodes}
        self._by_position = {node.order: node for node in self.nodes}
        self._clause_map = self._build_clause_map()

    # ---- 基础信息 ----

    @property
    def pages_total(self) -> int:
        return (max((node.page for node in self.nodes), default=-1) + 1)

    @property
    def chars_total(self) -> int:
        return sum(len(node.text) for node in self.nodes)

    def node(self, node_id: str) -> IndexedNode | None:
        return self._by_id.get(node_id)

    def nodes_by_page(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for node in self.nodes:
            counts[node.page] = counts.get(node.page, 0) + 1
        return counts

    # ---- 条款结构 ----

    def _build_clause_map(self) -> dict[str, IndexedNode]:
        """条款号 → 最近的条款标题节点（"第X条"）。"""
        mapping: dict[str, IndexedNode] = {}
        for node in self.nodes:
            match = _CLAUSE_NO_RE.match(node.text.strip())
            if match:
                clause = "第" + match.group(1) + "条"
                mapping.setdefault(clause, node)
        return mapping

    def resolve_reference(self, reference: str) -> IndexedNode | None:
        return self._clause_map.get(re.sub(r"\s+", "", reference))

    def find_by_quote(self, quote: str) -> IndexedNode | None:
        """按原文引文回绑节点（模型常写错 node_id，引文逐字存在即可定位）。"""
        needle = re.sub(r"\s+", "", quote or "")
        if len(needle) < 6:
            return None
        for node in self.nodes:
            if needle in re.sub(r"\s+", "", node.text):
                return node
        return None

    def heading_of(self, node: IndexedNode) -> IndexedNode | None:
        """回溯到该节点所属的最近条款标题（用于上下文标注）。"""
        current: IndexedNode | None = None
        for candidate in self.nodes:
            if candidate.order > node.order:
                break
            if candidate.is_heading:
                current = candidate
        return current

    # ---- 候选检索 ----

    def search(self, terms: list[str], *, limit: int = 200) -> list[IndexedNode]:
        hits: list[IndexedNode] = []
        for node in self.nodes:
            if any(term and term in node.text for term in terms):
                hits.append(node)
                if len(hits) >= limit:
                    break
        return hits

    def _context_nodes(self, node: IndexedNode, window: int) -> list[IndexedNode]:
        context = []
        for offset in range(-window, window + 1):
            candidate = self._by_position.get(node.order + offset)
            if candidate is not None:
                context.append(candidate)
        return context

    def context_of(self, node: IndexedNode, window: int = 1) -> list[IndexedNode]:
        """相邻上下文节点（含自身位置附近 window 个节点）。"""
        return self._context_nodes(node, window)

    def build_groups(self, topics: list[Topic] | None = None, *,
                     topic_chars: int = DEFAULT_TOPIC_CHARS,
                     total_chars: int = DEFAULT_TOTAL_CHARS
                     ) -> tuple[list[CandidateGroup], list[str]]:
        """按主题组织候选原文；返回 (分组, 覆盖缺口说明)。"""
        topics = topics or DEFAULT_TOPICS
        groups: list[CandidateGroup] = []
        gaps: list[str] = []
        used_total = 0
        for topic in topics:
            hits = self.search(topic.terms, limit=topic.max_nodes * 3)
            if not hits:
                groups.append(CandidateGroup(topic=topic.key, title=topic.title))
                gaps.append(f"主题「{topic.title}」未检索到候选原文")
                continue
            picked: list[IndexedNode] = []
            seen: set[str] = set()
            truncated = False
            dropped = 0
            # 候选锚点按页轮转挑选：避免"只取文档前部的命中"，保证覆盖全文各处
            by_page: dict[int, list[IndexedNode]] = {}
            for hit in hits:
                by_page.setdefault(hit.page, []).append(hit)
            anchors: list[IndexedNode] = []
            page_order = sorted(by_page)
            round_index = 0
            while len(anchors) < topic.max_nodes:
                progressed = False
                for page in page_order:
                    bucket = by_page[page]
                    if round_index < len(bucket):
                        anchors.append(bucket[round_index])
                        progressed = True
                        if len(anchors) >= topic.max_nodes:
                            break
                if not progressed:
                    break
                round_index += 1
            for hit in anchors:
                candidates = self._context_nodes(hit, topic.neighbor_window)
                for ref in extract_references(hit.text):
                    resolved = self.resolve_reference(ref)
                    if resolved is not None:
                        candidates.append(resolved)
                for candidate in candidates:
                    if candidate.node_id in seen:
                        continue
                    if len(picked) >= topic.max_nodes:
                        dropped += 1
                        continue
                    if used_total + len(candidate.text) > total_chars:
                        dropped += 1
                        truncated = True
                        continue
                    text = candidate.text
                    node_truncated = False
                    if len(text) > MAX_NODE_CHARS:
                        text = text[:MAX_NODE_CHARS]
                        node_truncated = True
                        truncated = True
                    picked.append(IndexedNode(
                        node_id=candidate.node_id, page=candidate.page,
                        text=text, type=candidate.type,
                        precision=candidate.precision, order=candidate.order,
                        is_heading=candidate.is_heading,
                        truncated=node_truncated))
                    seen.add(candidate.node_id)
                    used_total += len(text)
            picked.sort(key=lambda node: node.order)
            group = CandidateGroup(
                topic=topic.key, title=topic.title, nodes=picked,
                chars=sum(len(node.text) for node in picked),
                truncated=truncated, dropped_nodes=dropped)
            groups.append(group)
            if truncated:
                gaps.append(f"主题「{topic.title}」因预算截断，丢弃 {dropped} 个候选节点")
            elif dropped:
                gaps.append(f"主题「{topic.title}」节点数超上限，丢弃 {dropped} 个候选节点")
        return groups, gaps

    def coverage(self, groups: list[CandidateGroup]) -> dict:
        pages_with_candidates = sorted({node.page for group in groups
                                        for node in group.nodes})
        nodes_in_candidates = len({node.node_id for group in groups
                                   for node in group.nodes})
        return {
            "pages_total": self.pages_total,
            "pages_with_text": len({node.page for node in self.nodes}),
            "pages_with_candidates": pages_with_candidates,
            "nodes_total": len(self.nodes),
            "nodes_in_candidates": nodes_in_candidates,
            "groups_total": len(groups),
            "candidate_chars": sum(group.chars for group in groups),
        }
