"""P4 扩展 + 阶段1/2/3：token/成本/错误/TTFT、三维度上下文、Sink 持久化"""
import asyncio
import json

from langchain_core.messages import HumanMessage

from core.llm.factory import llm_factory
from core.llm.model_type import ModelType
from core.llm.observability import (
    InMemorySink,
    JsonlSink,
    get_current_recorder,
    record_llm_calls,
    step_context,
    workflow_context,
    wrap_llm,
)
from tests.conftest import FakeLLM, FakeMessage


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
    assert get_current_recorder() is None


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
    monkeypatch.setitem(llm_factory._models, ModelType.QWEN_3_5_FLASH, FakeLLM())
    model = llm_factory.get_model(ModelType.QWEN_3_5_FLASH)
    with record_llm_calls() as rec:
        asyncio.run(model.ainvoke([HumanMessage(content="你好")]))
    assert len(rec.records) == 1
    assert rec.records[0].model_name == ModelType.QWEN_3_5_FLASH.value


def test_wrapper_idempotent():
    once = wrap_llm(FakeLLM(), model_name="fake")
    twice = wrap_llm(once, model_name="fake")
    assert twice is once


# ---------------------------------------------------------------------------
# 阶段 1：token / 成本 / 错误 / TTFT
# ---------------------------------------------------------------------------

def test_usage_metadata_parsed_and_costed():
    llm = FakeLLM()
    msg = FakeMessage("回答")
    msg.usage_metadata = {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150}
    llm.text = None
    async def ainvoke(messages, **kw):
        return msg
    llm.ainvoke = ainvoke
    wrapped = wrap_llm(llm, model_name="bailian-qwen-max")
    with record_llm_calls() as rec:
        asyncio.run(wrapped.ainvoke([HumanMessage(content="q")]))
    r = rec.records[0]
    assert r.input_tokens == 100 and r.output_tokens == 50
    assert r.tokens_estimated is False
    # qwen-max 价格表存在时成本应大于 0
    assert r.cost > 0


def test_no_usage_means_zero_tokens_and_zero_cost():
    wrapped = wrap_llm(FakeLLM(), model_name="bailian-qwen-max")
    with record_llm_calls() as rec:
        asyncio.run(wrapped.ainvoke([HumanMessage(content="q")]))
    r = rec.records[0]
    assert r.input_tokens == 0 and r.output_tokens == 0
    assert r.cost == 0.0  # 无真实 token 不估算成本（诚实记录）


def test_stream_records_ttft():
    async def astream(messages, **kw):
        yield FakeMessage("第")
        yield FakeMessage("一")
        yield FakeMessage("段")
    llm = FakeLLM()
    llm.astream = astream
    wrapped = wrap_llm(llm, model_name="fake")
    with record_llm_calls() as rec:
        _drain(wrapped.astream([HumanMessage(content="q")]))
    r = rec.records[0]
    assert r.kind == "stream"
    assert r.ttft_ms is not None and r.ttft_ms >= 0


def test_error_is_recorded_and_reraised():
    async def boom(messages, **kw):
        raise RuntimeError("api down")
    llm = FakeLLM()
    llm.ainvoke = boom
    wrapped = wrap_llm(llm, model_name="fake")
    rec = record_llm_calls()
    try:
        with rec:
            asyncio.run(wrapped.ainvoke([HumanMessage(content="q")]))
        raise AssertionError("应抛出异常")
    except RuntimeError:
        pass
    assert len(rec.recorder.records) == 1
    assert "api down" in rec.recorder.records[0].error


# ---------------------------------------------------------------------------
# 阶段 2：workflow / step / session / tenant 上下文打标
# ---------------------------------------------------------------------------

def test_workflow_and_step_context_stamped():
    wrapped = wrap_llm(FakeLLM(), model_name="fake")
    with record_llm_calls() as rec:
        with workflow_context(workflow_id="w1", mode="intent",
                              session_id="s1", tenant_id="tenant-a"):
            with step_context("classify"):
                asyncio.run(wrapped.ainvoke([HumanMessage(content="q")]))
    r = rec.records[0]
    assert r.workflow_id == "w1"
    assert r.mode == "intent"
    assert r.step == "classify"
    assert r.session_id == "s1"
    assert r.tenant_id == "tenant-a"


def test_default_tenant_is_default():
    wrapped = wrap_llm(FakeLLM(), model_name="fake")
    with record_llm_calls() as rec:
        asyncio.run(wrapped.ainvoke([HumanMessage(content="q")]))
    assert rec.records[0].tenant_id == "default"


# ---------------------------------------------------------------------------
# 阶段 3：Sink 持久化
# ---------------------------------------------------------------------------

def test_inmemory_sink_receives_records():
    sink = InMemorySink()
    with record_llm_calls(sink=sink) as rec:
        asyncio.run(wrap_llm(FakeLLM(), "fake").ainvoke([HumanMessage(content="q")]))
    assert len(sink.records) == 1
    assert sink.records[0].model_name == "fake"


def test_jsonl_sink_roundtrip(tmp_path):
    path = tmp_path / "calls.jsonl"
    sink = JsonlSink(path)
    with record_llm_calls(sink=sink):
        with workflow_context(workflow_id="w9", mode="single_loop", tenant_id="t1"):
            with step_context("answer"):
                asyncio.run(wrap_llm(FakeLLM(), "fake").ainvoke([HumanMessage(content="q")]))
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    data = json.loads(lines[0])
    assert data["workflow_id"] == "w9"
    assert data["mode"] == "single_loop"
    assert data["step"] == "answer"
    assert data["tenant_id"] == "t1"


def test_sink_writes_even_on_exception(tmp_path):
    path = tmp_path / "calls.jsonl"
    sink = JsonlSink(path)
    llm = FakeLLM()
    async def boom(messages, **kw):
        raise RuntimeError("fail")
    llm.ainvoke = boom
    try:
        with record_llm_calls(sink=sink):
            asyncio.run(wrap_llm(llm, "fake").ainvoke([HumanMessage(content="q")]))
    except RuntimeError:
        pass
    assert len(path.read_text(encoding="utf-8").strip().splitlines()) == 1


def test_default_sink_fallback():
    """未显式传 sink 时，record_llm_calls 使用 configure_sink 配置的全局默认 sink。"""
    from core.llm.observability import configure_sink, get_default_sink

    sink = InMemorySink()
    configure_sink(sink)
    try:
        assert get_default_sink() is sink
        with record_llm_calls():  # 不显式传 sink
            asyncio.run(wrap_llm(FakeLLM(), "fake").ainvoke([HumanMessage(content="q")]))
        assert len(sink.records) == 1
    finally:
        configure_sink(None)
    assert get_default_sink() is None
