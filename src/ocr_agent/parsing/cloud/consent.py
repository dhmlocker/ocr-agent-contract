"""云端外发授权闸门（fail closed）。

规则（依据《项目启动配置与决策记录》第 5 节与总体设计）：
- 每一次向云端发送文档内容前，必须展示服务商、接收端点、发送范围、用途与
  费用提示，并取得用户对**当次操作**的明确同意；
- 未提供回调、回调拒绝或回调异常 → 一律拒绝（CLOUD_CONSENT_DENIED），
  不产生任何网络请求；
- Worker/后端侧还有第二道校验（validate_task_consent）：任务必须随带
  与本次解析一致的授权记录，防止仅靠界面按钮绕过。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

PROVIDER_DEEPSEEK = "DeepSeek-OCR（由硅基流动提供）"
PROVIDER_MINERU = "MinerU（mineru.net）"

ConsentCallback = Callable[["CloudConsentRequest"], bool]


@dataclass(frozen=True)
class CloudConsentRequest:
    """一次云端外发的完整信息（展示给用户并写入授权记录）。"""

    provider: str
    endpoint: str
    purpose: str
    file_name: str
    file_sha256: str
    pages: tuple[int, ...]
    payload_summary: str
    cost_note: str = "云端处理可能产生费用"

    @property
    def pages_count(self) -> int:
        return len(self.pages)

    def summary_lines(self) -> list[str]:
        return [
            f"服务商：{self.provider}",
            f"接收端点：{self.endpoint}",
            f"文件：{self.file_name}（SHA-256 {self.file_sha256[:16]}…）",
            f"上传范围：{self.payload_summary}",
            f"涉及页码（0 起）：{list(self.pages)}",
            f"用途：{self.purpose}",
            f"费用：{self.cost_note}",
            "授权仅对本次操作有效；拒绝后不会发出任何网络请求。",
        ]


def require_consent(callback: ConsentCallback | None,
                    request: CloudConsentRequest) -> None:
    """未授权/拒绝/异常 → ParsingError(CLOUD_CONSENT_DENIED)；不产生网络请求。"""
    from ocr_agent.parsing.runner import ParsingError  # 延迟导入避免循环

    if callback is None:
        raise ParsingError(
            "CLOUD_CONSENT_DENIED",
            "未提供云端外发授权确认（后端默认拒绝），未发送任何请求")
    try:
        granted = bool(callback(request))
    except Exception as exc:
        raise ParsingError(
            "CLOUD_CONSENT_DENIED",
            f"授权确认流程异常（未发送任何请求）: {type(exc).__name__}: {exc}") from exc
    if not granted:
        raise ParsingError(
            "CLOUD_CONSENT_DENIED",
            "用户拒绝云端外发（未发送任何请求）")


def validate_task_consent(consent: object, *, provider: str,
                          pages_count: int) -> list[str]:
    """后端二次校验任务随带的授权记录；返回问题列表（空 = 通过）。"""
    if not isinstance(consent, dict):
        return ["缺少云端外发授权记录"]
    problems: list[str] = []
    if consent.get("granted") is not True:
        problems.append("授权未确认（granted != true）")
    if consent.get("provider") != provider:
        problems.append(f"授权服务商不匹配: {consent.get('provider')!r}")
    pages_count_value = consent.get("pages_count")
    if not isinstance(pages_count_value, int) or pages_count_value != pages_count:
        problems.append(f"授权页数与任务不一致: {pages_count_value!r} != {pages_count}")
    if not consent.get("granted_at"):
        problems.append("缺少授权时间（granted_at）")
    return problems
