"""
路由模式策略（P2 模式注册表）

每个问答模式（intent / semantic / supervisor / single_loop）实现为一个
RouteStrategy，由 DomainSystem 的模式注册表统一分发。新增模式 = 新增一个类
并在 _register_modes 中注册一行，ask() 的 if/elif 链不再增长。

每个策略负责：
  1. 执行该模式的完整编排（分类 / 调度 / 单循环）
  2. 把内部异构的执行信息填充为统一的 AskResult（hit_domains / route_trace / metrics）
"""
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Dict, List, Optional
import time

from core.routing.intent import IntentClassifier, LegalQueryAnalyzer
from core.routing.condition import ConditionRouter
from core.workflows import team_supervisor_graph_workflow
from core.llm.observability import step_context
from core.utils.logger import get_logger
from domains.hk_law.results import AskResult, RouteStep, dedup

if TYPE_CHECKING:
    from domains.hk_law.system_base import DomainSystem

logger = get_logger(__name__)


class RouteStrategy(ABC):
    """问答模式策略基类。"""

    name: str = "base"
    description: str = ""
    supports_fastpath: bool = False

    @abstractmethod
    async def ask(
        self,
        system: "DomainSystem",
        query: str,
        history: Optional[list] = None,
        **kwargs,
    ) -> AskResult:
        """执行该模式并返回统一结果"""
        ...


# ---------------------------------------------------------------------------
# 模式一：意图识别 + 条件路由
# ---------------------------------------------------------------------------

class IntentConditionStrategy(RouteStrategy):
    name = "intent"
    description = "意图识别 + 条件路由（独立 LLM 分类后规则路由，适合单法域问题）"
    supports_fastpath = True

    async def ask(self, system, query, history=None, **kwargs) -> AskResult:
        classifier = IntentClassifier(
            intents=system.domains,
            intent_descriptions=system.domain_descriptions,
            model_type=system.model_type,
        )
        history_text = system.history_to_text(history)
        t0 = time.perf_counter()
        with step_context("classify"):
            intent_result = await classifier.classify(query, history=history_text)
        classify_ms = (time.perf_counter() - t0) * 1000
        await system.emit("intent", {
            "domain": intent_result.intent,
            "confidence": intent_result.confidence,
            "reason": intent_result.reason,
        })

        router = ConditionRouter.from_intent_map(
            {d: d for d in system.domains},
            default=system.domains[0] if system.domains else None,
        )
        target = router.route(intent_result.intent)

        agent = system.get_agent(target)
        t1 = time.perf_counter()
        with step_context("answer"):
            output = await agent.run(query, history=history)
        answer_ms = (time.perf_counter() - t1) * 1000

        return AskResult(
            mode=self.name,
            output=output,
            hit_domains=dedup([target]),
            route_trace=[
                RouteStep(step="classify", actor="intent_classifier", detail={
                    "intent": intent_result.intent,
                    "confidence": intent_result.confidence,
                    "reason": intent_result.reason,
                }, latency_ms=round(classify_ms, 1)),
                RouteStep(step="route", actor="condition_router",
                          detail={"intent": intent_result.intent, "target": target}),
                RouteStep(step="answer", actor=target, latency_ms=round(answer_ms, 1)),
            ],
            confidence=intent_result.confidence,
        )


# ---------------------------------------------------------------------------
# 模式二：Team Supervisor（LangGraph 版）
# ---------------------------------------------------------------------------

class SupervisorStrategy(RouteStrategy):
    name = "supervisor"
    description = "多 Agent 协作（Supervisor 每轮 LLM 决策，agent 间串行交接，适合跨法域问题）"

    async def ask(self, system, query, history=None, max_rounds: int = 2, **kwargs) -> AskResult:
        agent_instances = [system.get_agent(d) for d in system.domains]
        t0 = time.perf_counter()
        with step_context("coordinate"):
            result = await team_supervisor_graph_workflow(
                query,
                agents=agent_instances,
                supervisor_model=system.model_type,
                max_rounds=max_rounds,
                history=history,
                event_callback=system.event_callback,
            )
        coord_ms = (time.perf_counter() - t0) * 1000
        called = result.get("called_agents") or []
        trace = [
            RouteStep(step="coordinate", actor="supervisor",
                      detail={"round": h.get("round"), "next": h.get("agent"),
                              "reason": h.get("reason", "")},
                      latency_ms=round(coord_ms, 1))
            for h in (result.get("history") or [])
        ]
        # workflow 整体耗时归入首步（图内细分暂不可得）
        if trace:
            trace[0].latency_ms = round(coord_ms, 1)
        return AskResult(
            mode=self.name,
            output=result.get("output") or result.get("final_output") or "",
            hit_domains=dedup(called),
            route_trace=trace,
        )


# ---------------------------------------------------------------------------
# 模式三：语义分析 + 智能路由
# ---------------------------------------------------------------------------

class SemanticStrategy(RouteStrategy):
    name = "semantic"
    description = "语义分析 + 智能路由（解析法域/法条并改写查询，跨法域自动走 Supervisor）"
    supports_fastpath = True

    async def ask(self, system, query, history=None, max_rounds: int = 2, **kwargs) -> AskResult:
        analyzer = LegalQueryAnalyzer(
            domains=system.domains,
            domain_descriptions=system.domain_descriptions,
            model_type=system.model_type,
        )
        history_text = system.history_to_text(history)
        t0 = time.perf_counter()
        with step_context("analyze"):
            analysis = await analyzer.analyze(query, history=history_text)
        analyze_ms = (time.perf_counter() - t0) * 1000
        await system.emit("semantic", {
            "intent": analysis.intent,
            "jurisdictions": analysis.jurisdictions,
            "statutes": analysis.statutes,
            "rewritten_query": analysis.rewritten_query,
            "is_cross_domain": analysis.is_cross_domain,
            "confidence": analysis.confidence,
            "reason": analysis.reason,
        })
        analyze_step = RouteStep(step="analyze", actor="legal_query_analyzer", detail={
            "intent": analysis.intent,
            "jurisdictions": analysis.jurisdictions,
            "statutes": analysis.statutes,
            "is_cross_domain": analysis.is_cross_domain,
            "confidence": analysis.confidence,
        }, latency_ms=round(analyze_ms, 1))

        extra = {
            "intent": analysis.intent,
            "jurisdictions": analysis.jurisdictions,
            "statutes": analysis.statutes,
            "rewritten_query": analysis.rewritten_query,
            "is_cross_domain": analysis.is_cross_domain,
            "reason": analysis.reason,
        }

        # 单法域：直接路由
        if not analysis.is_cross_domain and len(analysis.jurisdictions) == 1:
            target = analysis.jurisdictions[0]
            agent = system.get_agent(target)
            t1 = time.perf_counter()
            with step_context("answer"):
                output = await agent.run(
                    query,
                    history=history,
                    rewritten_query=analysis.rewritten_query,
                    statutes=analysis.statutes,
                )
            answer_ms = (time.perf_counter() - t1) * 1000
            return AskResult(
                mode=self.name,
                output=output,
                hit_domains=dedup([target]),
                route_trace=[
                    analyze_step,
                    RouteStep(step="route", actor="semantic_router",
                              detail={"routing": "direct", "target": target}),
                    RouteStep(step="answer", actor=target, latency_ms=round(answer_ms, 1)),
                ],
                confidence=analysis.confidence,
                extra=extra,
            )

        # 跨法域：仅调度涉及法域，走 Supervisor
        involved = [d for d in analysis.jurisdictions if d in system.domains]
        if not involved:
            involved = system.domains[:1]
            extra["is_cross_domain"] = False
        involved_agents = [system.get_agent(d) for d in involved]
        enhanced_query = (
            f"[语义分析] 该问题涉及法域：{', '.join(analysis.jurisdictions)}；"
            f"涉及法条：{', '.join(analysis.statutes) if analysis.statutes else '未明确'}；"
            f"核心意图：{analysis.intent}。\n\n"
            f"[原始问题] {query}"
        )
        t1 = time.perf_counter()
        with step_context("coordinate"):
            result = await team_supervisor_graph_workflow(
                enhanced_query,
                agents=involved_agents,
                supervisor_model=system.model_type,
                max_rounds=max_rounds,
                history=history,
                event_callback=system.event_callback,
            )
        coord_ms = (time.perf_counter() - t1) * 1000
        called = result.get("called_agents") or []
        trace = [analyze_step, RouteStep(step="route", actor="semantic_router",
                                         detail={"routing": "supervisor", "involved": involved})]
        trace.extend(
            RouteStep(step="coordinate", actor="supervisor",
                      detail={"round": h.get("round"), "next": h.get("agent")},
                      latency_ms=round(coord_ms, 1))
            for h in (result.get("history") or [])
        )
        return AskResult(
            mode=self.name,
            output=result.get("output") or result.get("final_output") or "",
            hit_domains=dedup(called),
            route_trace=trace,
            confidence=analysis.confidence,
            extra=extra,
        )


# ---------------------------------------------------------------------------
# 模式四：单主循环 + Skills
# ---------------------------------------------------------------------------

class SingleLoopStrategy(RouteStrategy):
    name = "single_loop"
    description = "单循环 + Skills（无路由器/子 Agent，法域路由与检索都在同一主循环内）"

    async def ask(self, system, query, history=None, **kwargs) -> AskResult:
        await system.emit("single_loop", {"query": query[:200]})
        agent = system.get_single_loop_agent()
        if hasattr(agent, "reset_run_stats"):
            agent.reset_run_stats()

        t0 = time.perf_counter()
        with step_context("single_loop"):
            output = await agent.run(query, history=history)
        loop_ms = (time.perf_counter() - t0) * 1000

        domains = agent.searched_domains if hasattr(agent, "searched_domains") else []
        skills = agent.loaded_skills if hasattr(agent, "loaded_skills") else []
        trace: List[RouteStep] = []
        for s in skills:
            trace.append(RouteStep(step="load_skill", actor="load_skill", detail={"skill": s}))
        for d in domains:
            trace.append(RouteStep(step="search", actor=d, detail={"tool": "search_legal_knowledge"}))
        trace.append(RouteStep(step="answer", actor=getattr(agent, "name", "single_loop"),
                               latency_ms=round(loop_ms, 1)))

        await system.emit("single_loop_result", {"domains": domains, "skills_loaded": skills})
        return AskResult(
            mode=self.name,
            output=output,
            hit_domains=dedup(domains),
            route_trace=trace,
            extra={"skills_loaded": skills},
        )


# ---------------------------------------------------------------------------
# 注册表
# ---------------------------------------------------------------------------

DEFAULT_STRATEGIES = [
    IntentConditionStrategy,
    SupervisorStrategy,
    SemanticStrategy,
    SingleLoopStrategy,
]


def build_mode_registry(extra: Optional[List[type]] = None) -> Dict[str, RouteStrategy]:
    """构建模式注册表。extra 传入策略类列表可追加自定义模式。"""
    registry: Dict[str, RouteStrategy] = {}
    for cls in [*DEFAULT_STRATEGIES, *(extra or [])]:
        strategy = cls()
        registry[strategy.name] = strategy
    return registry
