"""
DomainSystem —— 多法域多 Agent 系统的可复用基类（支持多轮对话）。

模式分发基于注册表（domains/hk_law/modes.py）：每个 RouteStrategy 实现一种
编排模式并返回统一的 AskResult。新增模式只需注册新策略，ask() 不再增长 if/elif。

多轮对话能力：
  - 通过 ConversationManager 管理历史窗口和持久化
  - Fast-Path 法域锁定优化连续追问（仅对 supports_fastpath 的模式生效）
  - 支持 /new 切换会话
"""
import uuid
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from core.llm.model_type import ModelType
from core.llm.observability import record_llm_calls, workflow_context
from core.session import ConversationManager, SessionStore, InMemorySessionStore
from domains.hk_law.modes import RouteStrategy, build_mode_registry
from domains.hk_law.results import AskResult
from core.utils.logger import get_logger

logger = get_logger(__name__)


class DomainSystem(ABC):
    """
    多法域多 Agent 系统的抽象基类（多轮对话版）。

    子类需要实现：
      - _create_agent(domain: str) -> Agent            创建指定法域的 Agent 实例
    可选实现：
      - _create_single_loop_agent() -> Agent           支持 single_loop 模式
      - _extra_mode_strategies() -> List[type]         注册自定义模式策略
    """

    def __init__(
        self,
        domains: List[str],
        domain_descriptions: Dict[str, str],
        model_type: ModelType = ModelType.GPT_4O,
        session_store: Optional[SessionStore] = None,
        event_callback=None,
    ):
        self.model_type = model_type
        self.domains = domains
        self._domain_descriptions = domain_descriptions
        self._agents: Dict[str, Any] = {}
        self._single_loop_agent: Optional[Any] = None
        self._event_callback = event_callback
        self._modes: Dict[str, RouteStrategy] = build_mode_registry(
            self._extra_mode_strategies()
        )
        self.session_manager = ConversationManager(
            store=session_store or InMemorySessionStore(),
            max_turns=10,
        )
        logger.info(
            f"[{self.__class__.__name__}] 初始化完成 | model={model_type.value} "
            f"domains={domains} modes={list(self._modes.keys())}"
        )

    # ------------------------------------------------------------------
    # 子类钩子
    # ------------------------------------------------------------------

    @abstractmethod
    def _create_agent(self, domain: str):
        """创建指定法域的 Agent 实例。子类必须实现。"""
        ...

    def _create_single_loop_agent(self):
        """创建单主循环 + Skills 模式的 Agent。默认不支持，子类可覆盖。"""
        raise NotImplementedError(
            f"{self.__class__.__name__} 未实现单主循环模式（_create_single_loop_agent）"
        )

    def _extra_mode_strategies(self) -> List[type]:
        """子类可返回额外的 RouteStrategy 类列表以注册自定义模式。"""
        return []

    # ------------------------------------------------------------------
    # 供 RouteStrategy 使用的公共访问器
    # ------------------------------------------------------------------

    @property
    def modes(self) -> Dict[str, RouteStrategy]:
        """模式注册表（name -> strategy）"""
        return self._modes

    @property
    def domain_descriptions(self) -> Dict[str, str]:
        return self._domain_descriptions

    def get_agent(self, domain: str):
        """懒加载法域 Agent 实例，并注入当前 event_callback。"""
        if domain not in self._agents:
            self._agents[domain] = self._create_agent(domain)
        if hasattr(self._agents[domain], "event_callback"):
            self._agents[domain].event_callback = self._event_callback
        return self._agents[domain]

    def get_single_loop_agent(self):
        """懒加载单主循环 Agent，并注入当前 event_callback。"""
        if self._single_loop_agent is None:
            self._single_loop_agent = self._create_single_loop_agent()
        if hasattr(self._single_loop_agent, "event_callback"):
            self._single_loop_agent.event_callback = self._event_callback
        return self._single_loop_agent

    @property
    def event_callback(self):
        """当前事件回调（供 RouteStrategy 透传给底层组件）"""
        return self._event_callback

    async def emit(self, event_type: str, data: Dict[str, Any]) -> None:
        """供策略推送事件（与 _emit 相同，公开给 RouteStrategy 使用）。"""
        await self._emit(event_type, data)

    @staticmethod
    def history_to_text(history: Optional[List[BaseMessage]]) -> str:
        """将 BaseMessage 列表转换为意图识别器可读的文本。"""
        if not history:
            return ""
        lines = []
        for msg in history:
            if isinstance(msg, HumanMessage):
                lines.append(f"用户: {msg.content[:200]}")
            elif isinstance(msg, AIMessage):
                lines.append(f"助手: {msg.content[:200]}")
        return "\n".join(lines[-6:])  # 只取最近 3 轮 human+ai

    # ------------------------------------------------------------------
    # 内部辅助
    # ------------------------------------------------------------------

    async def _emit(self, event_type: str, data: Dict[str, Any]) -> None:
        """如果设置了 event_callback，则推送事件。"""
        if self._event_callback is not None:
            try:
                await self._event_callback({"type": event_type, "data": data})
            except Exception as exc:
                logger.debug(f"[{self.__class__.__name__}] event_callback 异常（忽略）: {exc}")

    # ------------------------------------------------------------------
    # 统一入口
    # ------------------------------------------------------------------

    async def ask(
        self,
        query: str,
        mode: str = "intent",
        session_id: Optional[str] = None,
        event_callback=None,
        tenant_id: Optional[str] = None,
    ) -> AskResult:
        """
        统一入口（支持多轮对话，返回统一 AskResult）。

        Args:
            query: 用户问题
            mode: 模式名（见 self.modes，如 "intent" / "supervisor" / "semantic" / "single_loop"）
            session_id: 会话 ID（None 表示单轮 Stateless）
            event_callback: 可选的事件回调（用于 SSE 推送）
            tenant_id: 租户标识（用于 LLM 调用观测三维度统计，缺省 "default"）
        """
        if mode not in self._modes:
            raise ValueError(
                f"Unknown mode: {mode}. Use one of: {list(self._modes.keys())}"
            )

        if event_callback is not None:
            self._event_callback = event_callback

        # 收集当前请求的非 chunk events，用于持久化到 metadata
        request_events: List[Dict[str, Any]] = []
        original_callback = self._event_callback

        async def _wrapped_callback(evt: Dict[str, Any]) -> None:
            if evt.get("type") != "chunk":
                request_events.append(evt)
            if original_callback is not None:
                await original_callback(evt)

        self._event_callback = _wrapped_callback

        logger.info(
            f"[{self.__class__.__name__}] ask | mode={mode} "
            f"session={session_id or 'N/A'} query={query[:80]}"
        )
        await self._emit("start", {"mode": mode, "query": query[:200], "session_id": session_id})

        # 1. 加载历史（如有 session_id）
        history = []
        if session_id:
            history = await self.session_manager.load_history(session_id)

        strategy = self._modes[mode]

        # 2. Fast-Path 法域锁定（仅 supports_fastpath 的模式）
        fast_domain = None
        if session_id and strategy.supports_fastpath:
            fast_domain = await self.session_manager.check_fast_path_async(session_id, query)

        # 3. 执行当前轮（带 LLM 调用观测与 workflow/tenant 上下文）
        workflow_id = uuid.uuid4().hex[:12]
        with workflow_context(workflow_id=workflow_id, mode=mode,
                              session_id=session_id, tenant_id=tenant_id):
            with record_llm_calls() as recorder:
                if fast_domain and fast_domain in self.domains:
                    logger.info(f"[{self.__class__.__name__}] FastPath 命中 | domain={fast_domain}")
                    await self._emit("fastpath", {"domain": fast_domain})
                    agent = self.get_agent(fast_domain)
                    output = await agent.run(query, history=history)
                    result = AskResult(
                        mode=f"{mode}_fastpath",
                        output=output,
                        hit_domains=[fast_domain],
                        route_trace=[],
                        metrics={"fastpath": True},
                    )
                else:
                    result = await strategy.ask(self, query, history=history)

        result.metrics["llm_calls"] = len(recorder.records)
        result.metrics["llm_latency_ms"] = round(recorder.total_latency_ms, 1)
        result.metrics["workflow_id"] = workflow_id
        if fast_domain:
            result.metrics["fastpath"] = True

        await self._emit("done", {
            "mode": result.mode,
            "domains": result.hit_domains,
            "output": result.output[:500],
        })

        # 4. 保存当前轮到 Session
        if session_id:
            confidence = result.confidence if result.confidence is not None else 0.0
            await self.session_manager.append_turn(
                session_id, "human", query, metadata={"mode": mode}
            )
            await self.session_manager.append_turn(
                session_id,
                "ai",
                result.output,
                metadata={
                    "domain": result.hit_domains[0] if result.hit_domains else "unknown",
                    "hit_domains": result.hit_domains,
                    "mode": result.mode,
                    "confidence": confidence,
                    "fastpath": result.metrics.get("fastpath", False),
                    "llm_calls": result.metrics.get("llm_calls", 0),
                    "events": request_events,
                },
            )

        return result
