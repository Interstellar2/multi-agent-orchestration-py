"""
单主循环 + Skills 模式（香港法律域）

对应 Anthropic《When to fold subagents into your main agent loop》的落地：
把"意图识别路由器 + 5 个法域子 Agent"折叠为"一个 Agent、一个 ReAct 主循环"：

  - 法域路由   -> load_skill 工具调用（原 IntentClassifier/Supervisor 的 LLM 决策）
  - 法域知识   -> domains/hk_law/skills/*.md（原 5 个子 Agent 的 system_prompt，渐进式披露）
  - RAG 检索   -> search_legal_knowledge 工具调用（原 Agent 内置检索，跨法域时 domain 留空）

与多 Agent 模式（core/routing/*）的差异：
  - 没有独立的路由 LLM 调用和 agent 间交接，全部决策发生在同一个主循环内
  - 事件推送、循环检测直接复用 Agent._react_run（core/agents/base.py）

用法:
    from domains.hk_law.single_loop import HKLawSingleLoopAgent

    agent = HKLawSingleLoopAgent(domains=["criminal", ...], domain_descriptions={...})
    output = await agent.run("我被公司无故解雇，可以追讨什么赔偿？")
"""
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.language_models.chat_models import BaseChatModel

from core.agents.base import Agent
from core.agents.toolkit import ToolInfo, ToolProvider
from core.llm.model_type import ModelType
from core.skills import SkillRegistry
from core.utils.logger import get_logger
from domains.hk_law.rag.engine import DomainRetriever

logger = get_logger(__name__)

SKILLS_DIR = Path(__file__).parent / "skills"


# ---------------------------------------------------------------------------
# ToolProvider 实现
# ---------------------------------------------------------------------------


class SkillToolProvider(ToolProvider):
    """load_skill 工具：按需加载领域指引（渐进式披露的加载动作）。

    本身无状态依赖外部服务，无需实现 __aenter__/__aexit__。
    loaded_skills 记录本轮加载过的 skill，供上层统计/评估使用。
    """

    def __init__(self, registry: SkillRegistry):
        self._registry = registry
        self.loaded_skills: List[str] = []

    async def discover(self) -> List[ToolInfo]:
        return [
            ToolInfo(
                name="load_skill",
                description=(
                    "加载指定法域的详细工作指引（skill）。"
                    "处理某法域的法律问题前，先加载对应指引；"
                    f"可用: {', '.join(self._registry.names)}"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "skill 名称，如 employment",
                        }
                    },
                    "required": ["name"],
                },
            )
        ]

    async def invoke(self, tool_name: str, arguments: dict) -> str:
        if tool_name != "load_skill":
            raise ValueError(f"SkillToolProvider 不支持工具: {tool_name}")
        name = str(arguments.get("name", "")).strip()
        try:
            body = self._registry.load(name)
        except KeyError as exc:
            return f"Error: {exc}"
        self.loaded_skills.append(name)
        logger.info(f"[SkillToolProvider] 加载 skill | {name}")
        # 在工具结果中追加工作流提醒：ReAct 基座会在工具结果后催促“给出最终回答”，
        # 此处明确下一步必须是检索，防止加载 skill 后直接作答、跳过 RAG
        return (
            f"{body}\n\n"
            "[工作流提醒] 在给出最终回答之前，你还必须调用 search_legal_knowledge "
            "检索相关法律条文；完成检索后才能作答。"
        )


class LegalSearchToolProvider(ToolProvider):
    """search_legal_knowledge 工具：按法域检索法律条文。

    - 指定 domain：单法域检索（对应多 Agent 模式的单 Agent 路径）
    - domain 留空：串行检索全部法域并合并（对应多 Agent 模式的跨法域协作，
      但无需 supervisor 调度和 agent 间交接）

    DomainRetriever 为懒加载；ES 未启动时返回空结果而非抛错（与 HKLawAgent 行为一致）。
    searched_domains 记录本轮检索过的法域，供上层统计/评估使用。
    """

    def __init__(self, domains: List[str], top_k: int = 5):
        self._domains = list(domains)
        self._top_k = top_k
        self._retrievers: Dict[str, DomainRetriever] = {}
        self.searched_domains: List[str] = []

    def _get_retriever(self, domain: str) -> DomainRetriever:
        if domain not in self._retrievers:
            self._retrievers[domain] = DomainRetriever(domain=domain, top_k=self._top_k)
        return self._retrievers[domain]

    async def discover(self) -> List[ToolInfo]:
        return [
            ToolInfo(
                name="search_legal_knowledge",
                description=(
                    "检索香港法律条文片段。跨法域问题或不确定法域时省略 domain 参数"
                    "（将检索全部法域）；已确定法域时指定 domain 可提高精度。"
                    f"可用法域: {', '.join(self._domains)}"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "检索关键词/问题描述",
                        },
                        "domain": {
                            "type": "string",
                            "description": f"法域（可选）: {', '.join(self._domains)}",
                        },
                    },
                    "required": ["query"],
                },
            )
        ]

    async def invoke(self, tool_name: str, arguments: dict) -> str:
        if tool_name != "search_legal_knowledge":
            raise ValueError(f"LegalSearchToolProvider 不支持工具: {tool_name}")

        query = str(arguments.get("query", "")).strip()
        if not query:
            return "Error: query 参数不能为空"
        domain = arguments.get("domain") or None
        targets = [domain] if domain else self._domains

        logger.info(
            f"[LegalSearchToolProvider] 检索 | query={query[:80]} | domains={targets}"
        )
        parts: List[str] = []
        for d in targets:
            if d not in self._domains:
                return f"Error: 未知法域 '{d}'。可用: {', '.join(self._domains)}"
            self.searched_domains.append(d)
            docs: list = []
            try:
                docs = self._get_retriever(d).search(query)
            except Exception as exc:
                # ES 未启动、索引不存在、或网络问题：返回空结果提示，不中断主循环
                logger.warning(f"[LegalSearchToolProvider] 法域 {d} 检索失败: {exc}")
                parts.append(f"【{d}】检索不可用: {exc}")
                continue
            if docs:
                parts.append(f"【{d}】\n{self._format_docs(docs)}")

        if not parts:
            return "（未能检索到相关法律条文）"
        return "\n\n".join(parts)

    @staticmethod
    def _format_docs(docs: list) -> str:
        lines = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "未知来源")
            lines.append(f"[{i}] 来源：{source}\n{doc.page_content.strip()}")
        return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# 单主循环 Agent
# ---------------------------------------------------------------------------


class HKLawSingleLoopAgent(Agent):
    """香港法律单主循环 Agent。

    一个 Agent、一个 system prompt、一个 ReAct 主循环：
    法域判断、skill 加载、RAG 检索、回答生成全部在同一个上下文内完成。
    与 5 个法域子 Agent + 路由器的多 Agent 模式形成对比（见 scripts/benchmark.py）。
    """

    name = "hk_law_single_loop"
    system_prompt: str = ""  # 实例化时根据 skills 构建
    model_type: ModelType = ModelType.GPT_4O

    def __init__(
        self,
        domains: List[str],
        domain_descriptions: Dict[str, str],
        model_type: Optional[ModelType] = None,
        llm: Optional[BaseChatModel] = None,
        top_k: int = 5,
        skills_dir: Optional[Path] = None,
        event_callback=None,
    ):
        self.skills = SkillRegistry.from_markdown_dir(skills_dir or SKILLS_DIR)
        self.skill_provider = SkillToolProvider(self.skills)
        self.search_provider = LegalSearchToolProvider(domains, top_k=top_k)
        self.system_prompt = self._build_system_prompt(domain_descriptions)
        super().__init__(
            model_type=model_type,
            llm=llm,
            tools=[self.skill_provider, self.search_provider],
            event_callback=event_callback,
        )
        logger.info(
            f"[{self.name}] 初始化 | skills={self.skills.names} | domains={domains}"
        )

    async def run(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
        history: Optional[list] = None,
        **kwargs,
    ) -> str:
        """运行单主循环。

        ReAct 基座的通用提示会在每次工具结果后催促“给出最终回答”，
        与“load_skill -> search -> 回答”的多步工作流冲突；
        因此在 query 末尾附加工作流提醒，保证检索步骤不被跳过。
        """
        if self.tools:
            query = (
                f"{query}\n\n"
                "[工作流要求] 如尚未检索，请先调用 search_legal_knowledge 检索相关法律条文，"
                "然后基于已加载的 skill 指引和检索结果作答；只有完成检索后才能输出最终回答。"
            )
        return await super().run(query, context, history, **kwargs)

    def _build_system_prompt(self, domain_descriptions: Dict[str, str]) -> str:
        """统一身份 + skill 短描述清单（渐进式披露的第一层）。

        原多 Agent 模式中分散在 5 个子 Agent prompt 的身份句和免责条款在此统一，
        保证回答风格一致（消除 Frankenprompt）。
        """
        return (
            "你是一名香港法律资讯助手，统一处理刑事、民事、公司、雇佣、物业"
            "五个法域的法律咨询。你只能提供法律信息，不能替代执业律师的法律意见。\n\n"
            "可用领域指引（skills，短描述如下，详细指引需用 load_skill 工具按需加载）:\n"
            f"{self.skills.descriptions_text()}\n\n"
            "工作方式:\n"
            "1. 先判断问题涉及哪个或哪些法域；涉及某法域时，先用 load_skill 加载对应指引"
            "（简单问题可跳过，直接检索）。\n"
            "2. 每次作答前，必须至少调用一次 search_legal_knowledge 检索相关法律条文，"
            "禁止仅凭记忆回答；跨法域或法域不确定时，省略 domain 参数检索全部法域，"
            "也可以对每个相关法域分别检索。\n"
            "3. 基于已加载的 skill 指引和检索到的条文回答用户，引用条文时注明来源。\n"
            "4. 检索失败或条文不足时，基于你的知识谨慎作答，并建议用户咨询执业律师。\n"
            "重要：禁止在调用 search_legal_knowledge 之前输出最终回答。"
        )

    # ------------------------------------------------------------------
    # 运行统计（供评测/上层展示）
    # ------------------------------------------------------------------

    @property
    def loaded_skills(self) -> List[str]:
        """本轮加载过的 skills（保序去重）"""
        return list(dict.fromkeys(self.skill_provider.loaded_skills))

    @property
    def searched_domains(self) -> List[str]:
        """本轮检索过的法域（保序去重）"""
        return list(dict.fromkeys(self.search_provider.searched_domains))

    def reset_run_stats(self) -> None:
        """清空上一轮运行的统计记录"""
        self.skill_provider.loaded_skills.clear()
        self.search_provider.searched_domains.clear()
