"""阶段 3：三维度聚合统计（model / workflow(mode、step) / tenant）"""
from core.llm.observability import CallRecord
from core.llm.stats import aggregate, load_jsonl_records


def _records():
    return [
        CallRecord(model_name="m1", kind="chat", latency_ms=100.0,
                   input_tokens=10, output_tokens=20, cost=0.001,
                   mode="intent", step="classify", tenant_id="t1"),
        CallRecord(model_name="m1", kind="chat", latency_ms=300.0,
                   input_tokens=30, output_tokens=40, cost=0.003,
                   mode="intent", step="answer", tenant_id="t1"),
        CallRecord(model_name="m2", kind="chat", latency_ms=200.0,
                   input_tokens=50, output_tokens=60, cost=0.002, error="boom",
                   mode="single_loop", step="answer", tenant_id="t2"),
    ]


def test_aggregate_by_model():
    groups = aggregate(_records(), by="model")
    assert {g["key"] for g in groups} == {"m1", "m2"}
    m1 = next(g for g in groups if g["key"] == "m1")
    assert m1["calls"] == 2
    assert m1["total_input_tokens"] == 40
    assert m1["total_output_tokens"] == 60
    assert abs(m1["total_cost"] - 0.004) < 1e-9
    assert m1["errors"] == 0
    m2 = next(g for g in groups if g["key"] == "m2")
    assert m2["errors"] == 1


def test_aggregate_by_tenant_and_mode():
    by_tenant = aggregate(_records(), by="tenant")
    t1 = next(g for g in by_tenant if g["key"] == "t1")
    assert t1["calls"] == 2
    by_mode = aggregate(_records(), by="mode")
    intent = next(g for g in by_mode if g["key"] == "intent")
    assert intent["calls"] == 2
    assert intent["avg_latency_ms"] == 200.0
    assert intent["p95_latency_ms"] >= intent["avg_latency_ms"]


def test_aggregate_by_step():
    by_step = aggregate(_records(), by="step")
    answer = next(g for g in by_step if g["key"] == "answer")
    assert answer["calls"] == 2


def test_jsonl_roundtrip_and_aggregate(tmp_path):
    import asyncio

    from core.llm.observability import (
        JsonlSink, record_llm_calls, workflow_context, wrap_llm,
    )
    from langchain_core.messages import HumanMessage
    from tests.conftest import FakeLLM

    path = tmp_path / "calls.jsonl"
    wrapped = wrap_llm(FakeLLM(), "fake")
    with record_llm_calls(sink=JsonlSink(path)):
        with workflow_context(workflow_id="w", mode="semantic", tenant_id="t9"):
            asyncio.run(wrapped.ainvoke([HumanMessage(content="q")]))
    rows = load_jsonl_records(path)
    assert len(rows) == 1
    groups = aggregate(rows, by="tenant")
    assert groups[0]["key"] == "t9"
