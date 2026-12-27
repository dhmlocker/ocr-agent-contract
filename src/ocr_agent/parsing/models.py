"""DocumentIR 1.0 与 ParseRun 数据契约（阶段 2 · T1）。

结构严格遵循《核心技术与接口设计.md》第 3 节：
- Page：0 起页索引、页面尺寸（pt）、解析状态；
- Node：唯一 ID、类型（title/paragraph/list_item/table/other）、阅读顺序、父节点、来源 ID；
- Source：节点 ID、实际页码、原文引文、bbox（左上原点、0–1、可空）、precision、raw_ref（可空）；
- Table：仅行列可靠时生成，单元格带 span 与来源。

跨页条款由多个 Source 组成；同一 IR 的所有来源天然属于同一 parse_run_id
（IR 由单次解析构建，document 级字段即运行归属）。

任务包2 的向后兼容增量（缺省值保证旧产物仍合法）：
- Page.text_origin / Page.notes：本页文字来源与实测质量提示；
- Table.structure / Table.notes：结构可靠度与不完整原因；
- 多来源节点要求页码递增且不重复引用（跨页关联一致性）。

校验：`validate_ir_dict` 收集全部问题（供测试与诊断）；
`DocumentIR` 模型校验器复用同一套检查，非法数据在实例化时即被拒绝。
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

IR_SCHEMA_VERSION = "1.0"

ALLOWED_NODE_TYPES = ("title", "paragraph", "list_item", "table", "other")
ALLOWED_PRECISION = ("exact", "block", "page_only")
ALLOWED_PAGE_STATUS = ("ok", "ocr_pending", "failed")
ALLOWED_TEXT_ORIGIN = ("native", "cloud", "ocr")
ALLOWED_TABLE_STRUCTURE = ("verified", "partial")
ALLOWED_RUN_STATUS = ("completed", "partial", "failed")

BBOX_MIN, BBOX_MAX = 0.0, 1.0


class IRPage(BaseModel):
    index: int = Field(ge=0)
    width_pt: float = Field(gt=0)
    height_pt: float = Field(gt=0)
    status: Literal["ok", "ocr_pending", "failed"]
    # 本页文字的来源（原生文字层 / 云端解析 / 本地 OCR）；任务包2 增量字段，
    # 旧产物缺失时按 native 处理，不影响既有校验。
    text_origin: Literal["native", "cloud", "ocr"] = "native"
    # 解析质量提示（空页、云端未返回、结构不完整等），只写实测事实
    notes: list[str] = Field(default_factory=list)


class IRSource(BaseModel):
    id: str = Field(min_length=1)
    node_id: str = Field(min_length=1)
    page: int = Field(ge=0)
    quote: str = Field(min_length=1)
    # 左上原点、0–1；不能可靠定位时为 None（precision 必须为 page_only）
    bbox: tuple[float, float, float, float] | None = None
    precision: Literal["exact", "block", "page_only"]
    raw_ref: str | None = None


class IRNode(BaseModel):
    id: str = Field(min_length=1)
    type: Literal["title", "paragraph", "list_item", "table", "other"]
    order: int = Field(ge=1)
    parent_id: str | None = None
    text: str = Field(min_length=1)
    source_ids: list[str] = Field(min_length=1)


class IRTableCell(BaseModel):
    row: int = Field(ge=0)
    col: int = Field(ge=0)
    row_span: int = Field(default=1, ge=1)
    col_span: int = Field(default=1, ge=1)
    text: str = ""
    source_ids: list[str] = Field(default_factory=list)


class IRTable(BaseModel):
    id: str = Field(min_length=1)
    node_id: str = Field(min_length=1)
    rows: int = Field(ge=1)
    columns: int = Field(ge=1)
    cells: list[IRTableCell] = Field(default_factory=list)
    # 结构可靠度：verified=源行列自洽；partial=源行列不一致、按最宽行补齐
    # （只能保留可信文字，不得声称结构完整）。旧产物缺失时按 verified。
    structure: Literal["verified", "partial"] = "verified"
    notes: list[str] = Field(default_factory=list)


class DocumentIR(BaseModel):
    schema_version: Literal["1.0"]
    document_id: str = Field(min_length=1)
    parse_run_id: str = Field(min_length=1)
    pages: list[IRPage] = Field(min_length=1)
    nodes: list[IRNode] = Field(default_factory=list)
    sources: list[IRSource] = Field(default_factory=list)
    tables: list[IRTable] = Field(default_factory=list)

    @model_validator(mode="after")
    def _cross_checks(self) -> "DocumentIR":
        problems = collect_ir_problems(self.model_dump())
        if problems:
            raise ValueError("; ".join(problems))
        return self


class ParseRun(BaseModel):
    """一次解析运行的汇总记录（详细产物见 raw/ir 文件与 parse_runs 表）。"""

    id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    engine: str = Field(min_length=1)
    engine_version: str = Field(min_length=1)
    config_hash: str = Field(min_length=1)
    requested_pages: list[int]
    status: Literal["completed", "partial", "failed"]
    page_statuses: dict[str, str] = Field(default_factory=dict)  # "0" -> "ok"
    failed_pages: list[int] = Field(default_factory=list)
    raw_artifact: str
    ir_artifact: str | None = None
    created_at: str = Field(min_length=1)
    error: str | None = None


def _check_bbox(source: dict, problems: list[str]) -> None:
    bbox = source.get("bbox")
    sid = source.get("id", "?")
    precision = source.get("precision")
    if bbox is None:
        if precision != "page_only":
            problems.append(
                f"来源 {sid}: bbox 为空时 precision 必须为 page_only（当前 {precision!r}）")
        return
    if precision not in ("exact", "block"):
        problems.append(
            f"来源 {sid}: bbox 存在时 precision 应为 exact/block（当前 {precision!r}）")
        return
    if len(bbox) != 4:
        problems.append(f"来源 {sid}: bbox 必须为 4 元素")
        return
    values = [float(v) for v in bbox]
    if not all(BBOX_MIN <= v <= BBOX_MAX for v in values):
        problems.append(f"来源 {sid}: bbox 坐标必须在 0–1 内: {values}")
        return
    x0, y0, x1, y1 = values
    if not (x0 < x1 and y0 < y1):
        problems.append(f"来源 {sid}: bbox 左上/右下关系不成立: {values}")


def collect_ir_problems(ir: dict) -> list[str]:
    """对 IR dict 做全部交叉校验，返回问题列表（空列表 = 通过）。"""
    problems: list[str] = []

    if ir.get("schema_version") != IR_SCHEMA_VERSION:
        problems.append(f"schema_version 必须为 {IR_SCHEMA_VERSION!r}")

    pages: list[dict] = ir.get("pages") or []
    if not pages:
        problems.append("pages 不能为空")
    page_indexes: set[int] = set()
    for page in pages:
        idx = page.get("index")
        if not isinstance(idx, int) or idx < 0:
            problems.append(f"页索引非法: {idx!r}")
            continue
        if idx in page_indexes:
            problems.append(f"页索引重复: {idx}")
        page_indexes.add(idx)
        if not isinstance(page.get("width_pt"), (int, float)) or page.get("width_pt", 0) <= 0 \
                or not isinstance(page.get("height_pt"), (int, float)) or page.get("height_pt", 0) <= 0:
            problems.append(f"页 {idx}: 尺寸必须为正数")
        if page.get("status") not in ALLOWED_PAGE_STATUS:
            problems.append(f"页 {idx}: status 非法: {page.get('status')!r}")
        if page.get("text_origin", "native") not in ALLOWED_TEXT_ORIGIN:
            problems.append(f"页 {idx}: text_origin 非法: {page.get('text_origin')!r}")
        if not isinstance(page.get("notes", []), list):
            problems.append(f"页 {idx}: notes 必须为列表")

    nodes: list[dict] = ir.get("nodes") or []
    node_ids: set[str] = set()
    orders: set[int] = set()
    for node in nodes:
        nid = node.get("id")
        if not nid:
            problems.append("节点缺少 id")
            continue
        if nid in node_ids:
            problems.append(f"节点 id 重复: {nid}")
        node_ids.add(nid)
        if node.get("type") not in ALLOWED_NODE_TYPES:
            problems.append(f"节点 {nid}: type 非法: {node.get('type')!r}")
        order = node.get("order")
        if not isinstance(order, int) or order < 1:
            problems.append(f"节点 {nid}: order 必须为 >=1 的整数: {order!r}")
        elif order in orders:
            problems.append(f"节点 {nid}: order 重复: {order}")
        else:
            orders.add(order)
        if not isinstance(node.get("text"), str) or not node.get("text"):
            problems.append(f"节点 {nid}: text 不能为空")
        parent = node.get("parent_id")
        if parent is not None and parent not in node_ids:
            # 父节点应先于子节点出现（列表按顺序构建）
            problems.append(f"节点 {nid}: parent_id {parent!r} 不存在或顺序颠倒")
        for sid in node.get("source_ids") or []:
            if sid not in {s.get("id") for s in ir.get("sources") or []}:
                problems.append(f"节点 {nid}: 悬空来源 ID {sid!r}")

    sources: list[dict] = ir.get("sources") or []
    source_ids: set[str] = set()
    for source in sources:
        sid = source.get("id")
        if not sid:
            problems.append("来源缺少 id")
            continue
        if sid in source_ids:
            problems.append(f"来源 id 重复: {sid}")
        source_ids.add(sid)
        if source.get("node_id") not in node_ids:
            problems.append(f"来源 {sid}: node_id {source.get('node_id')!r} 不存在")
        page = source.get("page")
        if not isinstance(page, int) or page < 0 or page not in page_indexes:
            problems.append(f"来源 {sid}: 页码 {page!r} 不在已解析页中")
        if not isinstance(source.get("quote"), str) or not source.get("quote"):
            problems.append(f"来源 {sid}: quote 不能为空")
        _check_bbox(source, problems)

    for table in ir.get("tables") or []:
        tid = table.get("id", "?")
        if table.get("node_id") not in node_ids:
            problems.append(f"表格 {tid}: node_id 不存在")
        rows, cols = table.get("rows", 0), table.get("columns", 0)
        if not isinstance(rows, int) or rows < 1 or not isinstance(cols, int) or cols < 1:
            problems.append(f"表格 {tid}: rows/columns 必须 >=1")
        if table.get("structure", "verified") not in ALLOWED_TABLE_STRUCTURE:
            problems.append(f"表格 {tid}: structure 非法: {table.get('structure')!r}")
        if not isinstance(table.get("notes", []), list):
            problems.append(f"表格 {tid}: notes 必须为列表")
        occupied: set[tuple[int, int]] = set()
        for cell in table.get("cells") or []:
            if cell.get("row", 0) + cell.get("row_span", 1) > rows:
                problems.append(f"表格 {tid}: 单元格行范围越界")
            if cell.get("col", 0) + cell.get("col_span", 1) > cols:
                problems.append(f"表格 {tid}: 单元格列范围越界")
            for dr in range(int(cell.get("row_span", 1))):
                for dc in range(int(cell.get("col_span", 1))):
                    slot = (int(cell.get("row", 0)) + dr, int(cell.get("col", 0)) + dc)
                    if slot in occupied:
                        problems.append(f"表格 {tid}: 单元格位置重叠 {slot}")
                    occupied.add(slot)
            for sid in cell.get("source_ids") or []:
                if sid not in source_ids:
                    problems.append(f"表格 {tid}: 悬空来源 ID {sid!r}")

    # 跨页内容关联：多来源节点必须按页序递增且不重复引用同一个来源
    pages_by_source = {s.get("id"): s.get("page") for s in sources}
    for node in nodes:
        sids = node.get("source_ids") or []
        if len(sids) < 2:
            continue
        if len(set(sids)) != len(sids):
            problems.append(f"节点 {node.get('id')}: source_ids 重复引用")
            continue
        pages = [pages_by_source.get(sid) for sid in sids]
        if any(not isinstance(page, int) for page in pages):
            continue
        if pages != sorted(pages) or len(set(pages)) != len(pages):
            problems.append(
                f"节点 {node.get('id')}: 多来源页码必须递增且不重复: {pages}")

    return problems


def validate_ir_dict(ir: dict) -> list[str]:
    """校验 IR dict；返回问题列表（空 = 合法）。"""
    return collect_ir_problems(ir)
