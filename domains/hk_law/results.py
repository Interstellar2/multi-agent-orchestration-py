"""
统一问答结果模型（P1）

把原先四种模式各自为政的临时 dict（intent 用 domain、semantic 用 jurisdictions、
supervisor 用 called_agents、single_loop 用 domains）收敛为统一契约：
benchmark 提取、前端渲染、session 持久化不再需要为每种形状写兼容分支。
"""
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class RouteStep(BaseModel):
    """路由轨迹中的一步（用于追踪/评测/前端展示）。"""

    step: str = Field(description="步骤类型，如 classify / route / load_skill / search / answer")
    actor: str = Field(description="执行者，如 intent_classifier / supervisor / employment")
    detail: Dict[str, Any] = Field(default_factory=dict, description="步骤细节（意图、法域、工具参数等）")
    latency_ms: Optional[float] = Field(default=None, description="该步耗时（如可得）")


class AskResult(BaseModel):
    """DomainSystem.ask 的统一返回结构（所有模式必须填充）。"""

    mode: str = Field(description="路由模式名")
    output: str = Field(description="最终回答")
    hit_domains: List[str] = Field(default_factory=list, description="实际路由/检索命中的法域（保序去重）")
    route_trace: List[RouteStep] = Field(default_factory=list, description="执行轨迹")
    confidence: Optional[float] = Field(default=None, description="路由置信度（如可得）")
    metrics: Dict[str, Any] = Field(default_factory=dict, description="运行指标（llm_calls 等）")
    extra: Dict[str, Any] = Field(default_factory=dict, description="模式特有字段（skills_loaded / rewritten_query 等）")


def dedup(seq: List[str]) -> List[str]:
    """保序去重"""
    return list(dict.fromkeys(seq))
