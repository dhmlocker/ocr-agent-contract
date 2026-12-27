"""规则驱动的合同字段提取（阶段 3）。

从 DocumentIR 节点文本中按正则模式提取合同字段。
每个匹配产生 Finding + Evidence 引用。
规则针对结构化中文合同（条款编号+签署信息+付款安排）设计，
可泛化到同类合同文本。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# 提取模式定义


@dataclass
class FieldPattern:
    """一个字段的提取模式。"""
    field_name: str
    display_name: str
    patterns: list[re.Pattern]  # 按优先级排列
    value_group: int = 1        # 捕获组序号（0=整个匹配）
    requires_multiple_nodes: bool = False


# 中文金额数字（大写）
_CJK_AMOUNT = r"[零壹贰叁肆伍陆柒捌玖拾佰仟万亿]+"
# 数字金额
_NUM_AMOUNT = r"[\d,]+(?:\.\d+)?"
# 日期
_DATE = r"\d{4}年\d{1,2}月\d{1,2}日"
# 日期区间
_DATE_RANGE = rf"{_DATE}\s*至\s*{_DATE}"

_FIELD_PATTERNS: list[FieldPattern] = [
    FieldPattern("party_a", "甲方/委托方/出租方", [
        re.compile(r"甲方[（(][^）)]*[）)][：:]\s*(.+)"),
        re.compile(r"出租方[（(]甲方[）)][：:]\s*(.+)"),
        re.compile(r"甲方[：:]\s*(.+)"),
    ]),
    FieldPattern("party_b", "乙方/受托方/承租方", [
        re.compile(r"乙方[（(][^）)]*[）)][：:]\s*(.+)"),
        re.compile(r"承租方[（(]乙方[）)][：:]\s*(.+)"),
        re.compile(r"乙方[：:]\s*(.+)"),
    ]),
    FieldPattern("total_amount_text", "合同金额（大写）", [
        re.compile(r"(?:总价款|费用总额|月租金)(?:为|是)[：:]?\s*(人民币.+?)[。.\s]*$"),
        re.compile(r"(人民币(?:%s)%s)" % (_CJK_AMOUNT, r"（￥%s）" % _NUM_AMOUNT)),
    ]),
    FieldPattern("total_amount_numeric", "合同金额（数字）", [
        re.compile(r"￥(%s)" % _NUM_AMOUNT),
    ]),
    FieldPattern("sign_date", "签署日期", [
        re.compile(r"(?:签署日期|签订日期)[：:]\s*(%s)" % _DATE),
    ]),
    FieldPattern("performance_period", "履行期限", [
        re.compile(r"(?:履行期限|服务期限|租赁期限)[：:]\s*(.+)"),
        re.compile(r"(自%s至%s)" % (_DATE, _DATE)),
        re.compile(r"(自%s起至%s止)" % (_DATE, _DATE)),
    ]),
    FieldPattern("payment_ratio", "付款比例", [
        re.compile(r"支付[合同总价款的]*\s*(\d+%)/?"),
        re.compile(r"支付上季度的(\d+)%"),
    ]),
    FieldPattern("payment_trigger", "付款触发条件", [
        re.compile(r"(?:预付款|尾款|服务费)[：:](.+?)[，,。]"),
        re.compile(r"(本合同签订后%s内)" % r"[一二三四五六七八九十\d]+个?工作日"),
        re.compile(r"(验收合格后%s内)" % r"[一二三四五六七八九十\d]+个?工作日"),
        re.compile(r"(每季度首月%s内)" % r"[一二三四五六七八九十\d]+日"),
        re.compile(r"(每月%s前)" % r"[一二三四五六七八九十\d]+日"),
    ]),
    FieldPattern("penalty", "违约金", [
        re.compile(r"(每逾期一日按.+?违约金)"),
    ]),
    FieldPattern("deposit", "押金", [
        re.compile(r"押金(?:为|是)\s*(.+?)[，,。]"),
    ]),
    FieldPattern("payment_day", "付款日", [
        re.compile(r"(每月%s前)支付" % r"[一二三四五六七八九十\d]+日"),
    ]),
    FieldPattern("premises", "房屋地址", [
        re.compile(r"房屋位于(.+?)[。.]"),
    ]),
]


def _normalize_value(value: str) -> str:
    """字段值比较用归一化（去空白，忽略全半角括号差异）。"""
    return re.sub(r"\s+", "", value or "").replace("(", "（").replace(")", "）")


def _is_same_entity(primary: str, other: str) -> bool:
    """判断两处出现是否指同一对象（仅用于"是否作为佐证"）。

    规则是通用的：归一化后完全相同，或短的一方被长的一方包含（如签署页写作
    "XX公司（盖章）"）。**不改写字段值**，只是把后续页面同指出现登记为证据。
    """
    left, right = _normalize_value(primary), _normalize_value(other)
    if not left or not right:
        return False
    if left == right:
        return True
    if min(len(left), len(right)) < 4:  # 过短的值（如"30%"）不做包含判断
        return False
    return left in right or right in left


def extract_fields(ir_nodes: list[dict]) -> list[dict]:
    """从 IR 节点文本提取合同字段（遍历整份文档的全部节点）。

    行为说明（任务包2 定向修复）：
    - **字段值**取文档阅读顺序中的首个匹配（不改变原有取值语义）；
    - 同一字段在后续页面再次出现（如封面与签署页重复出现甲乙方）时，作为
      **补充证据**一并返回（``matches``），不再像旧实现那样直接丢弃，
      使结果能体现"整份合同都参与了分析"；
    - 只有与首个值**同值**的出现才作为佐证（不同值不合并，避免张冠李戴）。

    返回 [{"field_name", "display_name", "value", "node_id", "page_number",
           "quote", "precision", "matches": [...]}]
    """
    found: dict[str, dict] = {}
    for node in ir_nodes:
        text = node.get("text", "")
        page = node.get("page", 0)
        node_id = node.get("id", "")
        for fp in _FIELD_PATTERNS:
            for pattern in fp.patterns:
                match = pattern.search(text)
                if not match:
                    continue
                value = match.group(fp.value_group).strip()
                if not value:
                    continue
                evidence = {
                    "node_id": node_id,
                    "page_number": page,
                    "quote": text[:200],
                    # 定位精度来自 IR Source：未核实的坐标不得标记为可定位
                    "precision": str(node.get("precision") or "page_only"),
                }
                entry = found.get(fp.field_name)
                if entry is None:
                    found[fp.field_name] = {
                        "field_name": fp.field_name,
                        "display_name": fp.display_name,
                        "value": value,
                        "node_id": node_id,
                        "page_number": page,
                        "quote": text[:200],
                        "precision": evidence["precision"],
                        "matches": [evidence],
                    }
                elif (_is_same_entity(entry["value"], value)
                      and all(m["node_id"] != node_id
                              for m in entry["matches"])):
                    entry["matches"].append(evidence)
                break  # 同一节点同一字段只取优先级最高的模式
    return list(found.values())


def extract_all_field_values(ir_nodes: list[dict]) -> dict[str, str]:
    """提取全部字段值为简单 dict（供与真值对比）。"""
    results = extract_fields(ir_nodes)
    return {r["field_name"]: r["value"] for r in results}
