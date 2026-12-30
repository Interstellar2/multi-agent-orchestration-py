"""P1: 四种模式统一返回 AskResult（内部全部由替身组成，不打真实 LLM/ES）"""
import asyncio

import pytest

from domains.hk_law.results import AskResult
from tests.conftest import FakeDomainAgent, FakeLegalQueryAnalyzer, FakeSingleLoopAgent


def _ask(system, query, mode, session_id=None):
    return asyncio.run(system.ask(query, mode=mode, session_id=session_id))


def test_all_modes_return_unified_result(law_system):
    for mode in ("intent", "semantic", "supervisor", "single_loop"):
        result = _ask(law_system, "我被公司无故解雇怎么办？", mode)
        assert isinstance(result, AskResult), f"模式 {mode} 未返回 AskResult"
        assert result.mode == mode
        assert result.output, f"模式 {mode} 输出为空"
        assert result.hit_domains, f"模式 {mode} 缺少命中法域"
        assert result.route_trace, f"模式 {mode} 缺少路由轨迹"


def test_hit_domains_match_expected_shape(law_system):
    r_intent = _ask(law_system, "q", "intent")
    assert r_intent.hit_domains == ["criminal"]  # domains[0]

    r_single = _ask(law_system, "q", "single_loop")
    assert r_single.hit_domains == ["employment"]

    r_sup = _ask(law_system, "q", "supervisor")
    assert r_sup.hit_domains == ["criminal"]


def test_metrics_include_llm_call_count(law_system):
    for mode in ("intent", "semantic", "supervisor", "single_loop"):
        result = _ask(law_system, "q", mode)
        assert "llm_calls" in result.metrics
        assert isinstance(result.metrics["llm_calls"], int)
        assert "llm_latency_ms" in result.metrics


def test_confidence_populated_for_analyzer_modes(law_system):
    assert _ask(law_system, "q", "intent").confidence == 0.9
    assert _ask(law_system, "q", "semantic").confidence == 0.9


def test_route_trace_has_actors(law_system):
    r = _ask(law_system, "q", "single_loop")
    actors = [s.actor for s in r.route_trace]
    assert "hk_law_single_loop" in actors
    r2 = _ask(law_system, "q", "intent")
    actors2 = [s.actor for s in r2.route_trace]
    assert "intent_classifier" in actors2
    assert "criminal" in actors2


def test_semantic_cross_domain_goes_supervisor(law_system, monkeypatch):
    from core.routing.intent import LegalQueryAnalysis
    FakeLegalQueryAnalyzer.next_result = LegalQueryAnalysis(
        intent="法律咨询",
        jurisdictions=["employment", "company"],
        statutes=[],
        rewritten_query="q",
        is_cross_domain=True,
        confidence=0.8,
        reason="fake cross",
    )
    result = _ask(law_system, "被解雇且欠薪", "semantic")
    assert result.mode == "semantic"
    assert set(result.hit_domains) == {"employment"}  # fake supervisor 调 involved 第一个法域
    assert result.extra["is_cross_domain"] is True
    actors = [s.actor for s in result.route_trace]
    assert "legal_query_analyzer" in actors
    assert "supervisor" in actors


def test_unknown_mode_raises(law_system):
    with pytest.raises(ValueError, match="single_loop"):
        _ask(law_system, "q", "no_such_mode")


def test_single_loop_extra_keeps_skills(law_system):
    result = _ask(law_system, "q", "single_loop")
    assert result.extra.get("skills_loaded") == ["employment"]


def test_fastpath_locks_domain(law_system):
    """同一 session 连续短追问命中 Fast-Path：跳过意图分类器。

    Fast-Path 规则要求最近 2 轮 AI 元数据法域一致，因此需要第 3 问才触发。
    """
    sid = "test-fastpath"
    _ask(law_system, "我被公司无故解雇怎么办？", "intent", session_id=sid)
    _ask(law_system, "那赔偿怎么算？", "intent", session_id=sid)
    # 第三问：短追问 + 已有 2 轮一致法域元数据，应命中 fastpath（规则判断，不需要 LLM）
    result = _ask(law_system, "那赔偿怎么算？", "intent", session_id=sid)
    assert result.hit_domains == ["criminal"]
    assert result.metrics.get("fastpath") is True
