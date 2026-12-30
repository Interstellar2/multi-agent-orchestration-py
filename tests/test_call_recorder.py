"""P4: LLM 调用观测（CallRecorder）"""
import asyncio

from langchain_core.messages import HumanMessage

from core.llm.factory import llm_factory
from core.llm.model_type import ModelType
from core.llm.observability import get_current_recorder, record_llm_calls, wrap_llm
from tests.conftest import FakeLLM


def _drain(stream):
    async def run():
        async for _ in stream:
            pass
    return asyncio.run(run())


def test_wrapper_counts_ainvoke_and_astream():
    wrapped = wrap_llm(FakeLLM(), model_name="fake")
    with record_llm_calls() as rec:
        asyncio.run(wrapped.ainvoke([HumanMessage(content="a")]))
        _drain(wrapped.astream([HumanMessage(content="b")]))
    assert len(rec.records) == 2
    assert all(r.latency_ms >= 0 for r in rec.records)
    assert {r.kind for r in rec.records} == {"chat", "stream"}


def test_wrapper_silent_without_context():
    wrapped = wrap_llm(FakeLLM(), model_name="fake")
    asyncio.run(wrapped.ainvoke([HumanMessage(content="a")]))
    assert get_current_recorder() is None  # 未开启记录时零开销、无副作用


def test_nested_contexts_isolated():
    wrapped = wrap_llm(FakeLLM(), model_name="fake")
    with record_llm_calls() as outer:
        asyncio.run(wrapped.ainvoke([HumanMessage(content="a")]))
        with record_llm_calls() as inner:
            asyncio.run(wrapped.ainvoke([HumanMessage(content="b")]))
        asyncio.run(wrapped.ainvoke([HumanMessage(content="c")]))
    assert len(outer.records) == 2
    assert len(inner.records) == 1


def test_wrapper_covers_structured_output():
    from core.routing.intent import IntentResult
    llm = FakeLLM(structured=IntentResult(intent="employment", confidence=0.9, reason="fake"))
    wrapped = wrap_llm(llm, model_name="fake")
    with record_llm_calls() as rec:
        structured = wrapped.with_structured_output(IntentResult)
        result = asyncio.run(structured.ainvoke([HumanMessage(content="q")]))
    assert result.intent == "employment"
    assert len(rec.records) == 1


def test_factory_models_are_wrapped(monkeypatch):
    """llm_factory.get_model 返回的模型自动带埋点（P4 核心行为）。"""
    monkeypatch.setitem(llm_factory._models, ModelType.QWEN_3_5_FLASH, FakeLLM())
    model = llm_factory.get_model(ModelType.QWEN_3_5_FLASH)
    with record_llm_calls() as rec:
        asyncio.run(model.ainvoke([HumanMessage(content="你好")]))
    assert len(rec.records) == 1
    assert rec.records[0].model_name == ModelType.QWEN_3_5_FLASH.value


def test_wrapper_idempotent():
    once = wrap_llm(FakeLLM(), model_name="fake")
    twice = wrap_llm(once, model_name="fake")
    assert twice is once  # 重复包装被幂等跳过
