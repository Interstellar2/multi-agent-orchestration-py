"""P1: AskResult / RouteStep 统一结果模型"""
import pytest
from pydantic import ValidationError

from domains.hk_law.results import AskResult, RouteStep


def test_route_step_defaults():
    step = RouteStep(step="classify", actor="intent_classifier")
    assert step.detail == {}
    assert step.latency_ms is None


def test_ask_result_defaults():
    r = AskResult(mode="intent", output="回答")
    assert r.hit_domains == []
    assert r.route_trace == []
    assert r.confidence is None
    assert r.metrics == {}
    assert r.extra == {}


def test_ask_result_requires_mode_and_output():
    with pytest.raises(ValidationError):
        AskResult(mode="intent")
    with pytest.raises(ValidationError):
        AskResult(output="x")


def test_ask_result_serializable():
    r = AskResult(
        mode="single_loop",
        output="回答",
        hit_domains=["employment", "employment"],
        route_trace=[RouteStep(step="load_skill", actor="load_skill",
                               detail={"skill": "employment"})],
        confidence=0.9,
        metrics={"llm_calls": 3},
        extra={"skills_loaded": ["employment"]},
    )
    data = r.model_dump()
    assert data["hit_domains"] == ["employment", "employment"]
    assert data["route_trace"][0]["step"] == "load_skill"


def test_ask_result_json_roundtrip():
    r = AskResult(mode="supervisor", output="o", hit_domains=["civil"])
    r2 = AskResult.model_validate_json(r.model_dump_json())
    assert r2.hit_domains == ["civil"]
