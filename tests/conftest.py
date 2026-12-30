"""
pytest 公共夹具与测试替身（Fakes）

设计原则：所有测试不打真实 LLM / ES。
- FakeLLM: 实现 Agent 基座用到的最小接口（ainvoke/astream）
- FakeIntentClassifier / FakeLegalQueryAnalyzer: 替代两个结构化输出分类器
- FakeDomainAgent / FakeSingleLoopAgent: 替代法域 Agent 与单循环 Agent
"""
from typing import Any, Dict, List, Optional

import pytest

from core.routing.intent import IntentResult, LegalQueryAnalysis
from domains.hk_law.main import HKLawSystem


# ---------------------------------------------------------------------------
# LLM 替身
# ---------------------------------------------------------------------------

class FakeMessage:
    def __init__(self, content: str = ""):
        self.content = content


class FakeLLM:
    """只实现 Agent 基座用到的最小接口。"""

    def __init__(self, text: str = "这是假模型的回答。", structured=None):
        self.text = text
        self._structured = structured

    async def ainvoke(self, messages, **kwargs) -> FakeMessage:
        return FakeMessage(self.text)

    async def astream(self, messages, **kwargs):
        yield FakeMessage(self.text[: len(self.text) // 2 or 1])
        yield FakeMessage(self.text[len(self.text) // 2 or 1:])

    def with_structured_output(self, schema, **kwargs):
        structured = self._structured

        class _Runnable:
            async def ainvoke(self, messages, **kw):
                return structured

        return _Runnable()


# ---------------------------------------------------------------------------
# 分类器替身（monkeypatch 注入 modes.py 的引用）
# ---------------------------------------------------------------------------

class FakeIntentClassifier:
    """返回固定意图；可通过类属性 next_result 定制。"""

    next_result: Optional[IntentResult] = None

    def __init__(self, intents, intent_descriptions=None, model_type=None, llm=None):
        self.intents = intents

    async def classify(self, query: str, history: Optional[str] = None) -> IntentResult:
        if FakeIntentClassifier.next_result is not None:
            return FakeIntentClassifier.next_result
        return IntentResult(intent=self.intents[0], confidence=0.9, reason="fake")


class FakeLegalQueryAnalyzer:
    """返回固定分析结果；可通过类属性 next_result 定制（用于跨法域用例）。"""

    next_result: Optional[LegalQueryAnalysis] = None

    def __init__(self, domains, domain_descriptions=None, model_type=None, llm=None):
        self.domains = domains

    async def analyze(self, query: str, history: Optional[str] = None) -> LegalQueryAnalysis:
        if FakeLegalQueryAnalyzer.next_result is not None:
            return FakeLegalQueryAnalyzer.next_result
        return LegalQueryAnalysis(
            intent="法律咨询",
            jurisdictions=[self.domains[0]],
            statutes=[],
            rewritten_query=query,
            is_cross_domain=False,
            confidence=0.9,
            reason="fake",
        )


async def fake_supervisor_workflow(
    query: str,
    agents=None,
    model_type=None,
    llm=None,
    supervisor_model=None,
    supervisor_llm=None,
    max_rounds: int = 3,
    history=None,
    event_callback=None,
) -> Dict[str, Any]:
    """替代 team_supervisor_graph_workflow：直接返回固定的图执行结果。"""
    first = agents[0]
    return {
        "final_output": f"[fake supervisor] {first.name} 的回答",
        "output": f"[fake supervisor] {first.name} 的回答",
        "called_agents": [first.name],
        "history": [{"round": 1, "agent": first.name, "output": "fake output"}],
        "mode": "team_supervisor_graph",
    }


# ---------------------------------------------------------------------------
# Agent 替身
# ---------------------------------------------------------------------------

class FakeDomainAgent:
    """模拟 HKLawAgent：run 返回固定文本，带 name/domain。"""

    def __init__(self, domain: str):
        self.name = domain
        self.domain = domain
        self.system_prompt = f"fake prompt for {domain}"
        self.event_callback = None

    async def run(self, query, context=None, history=None, **kwargs) -> str:
        return f"[fake {self.domain}] 基于检索条文的回答"


class FakeSingleLoopAgent:
    """模拟 HKLawSingleLoopAgent：固定统计信息。"""

    def __init__(self, searched_domains: Optional[List[str]] = None,
                 loaded_skills: Optional[List[str]] = None):
        self.name = "hk_law_single_loop"
        self._searched = searched_domains or ["employment"]
        self._loaded = loaded_skills or ["employment"]
        self.event_callback = None

    async def run(self, query, context=None, history=None, **kwargs) -> str:
        return "[fake single_loop] 基于 skill 与检索条文的回答"

    @property
    def searched_domains(self) -> List[str]:
        return list(self._searched)

    @property
    def loaded_skills(self) -> List[str]:
        return list(self._loaded)

    def reset_run_stats(self) -> None:
        pass


# ---------------------------------------------------------------------------
# 系统夹具：全部内部依赖替换为替身
# ---------------------------------------------------------------------------

@pytest.fixture()
def law_system(monkeypatch):
    """返回内部全部由替身组成的 HKLawSystem，支持全部 4 种模式。"""
    from domains.hk_law import modes as modes_module

    monkeypatch.setattr(modes_module, "IntentClassifier", FakeIntentClassifier)
    monkeypatch.setattr(modes_module, "LegalQueryAnalyzer", FakeLegalQueryAnalyzer)
    monkeypatch.setattr(modes_module, "team_supervisor_graph_workflow", fake_supervisor_workflow)
    monkeypatch.setattr(
        HKLawSystem, "_create_agent",
        lambda self, domain: FakeDomainAgent(domain),
    )
    monkeypatch.setattr(
        HKLawSystem, "_create_single_loop_agent",
        lambda self: FakeSingleLoopAgent(),
    )

    FakeIntentClassifier.next_result = None
    FakeLegalQueryAnalyzer.next_result = None
    return HKLawSystem()


@pytest.fixture(autouse=True)
def _clean_fake_state():
    FakeIntentClassifier.next_result = None
    FakeLegalQueryAnalyzer.next_result = None
    yield
    FakeIntentClassifier.next_result = None
    FakeLegalQueryAnalyzer.next_result = None
