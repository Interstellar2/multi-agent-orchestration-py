"""benchmark 脚本的可测性：用假系统验证指标汇总逻辑"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import benchmark  # noqa: E402

from domains.hk_law.results import AskResult  # noqa: E402


class FakeSystem:
    """模拟 HKLawSystem：固定返回 unified AskResult"""

    async def ask(self, query, mode, session_id=None, event_callback=None):
        if event_callback:
            await event_callback({"type": "done", "data": {}})
        return AskResult(
            mode=mode,
            output=f"[{mode}] 回答",
            hit_domains=["employment"],
            metrics={"llm_calls": 2, "llm_latency_ms": 100.0},
        )


def test_run_one_collects_metrics():
    row = asyncio.run(benchmark.run_one(FakeSystem(), "intent", "test query"))
    assert row["error"] is None
    assert row["hit_domains"] == ["employment"]
    assert row["mode"] == "intent"
    assert row["elapsed_s"] >= 0
    assert row["llm_calls"] == 2


def test_benchmark_uses_injected_factory():
    rows = asyncio.run(
        benchmark.benchmark(
            model_type=None,
            modes=["single_loop"],
            cases=[{"query": "q1", "expected": {"employment"}}],
            system_factory=lambda model_type: FakeSystem(),
        )
    )
    assert len(rows) == 1
    assert rows[0]["domain_coverage"] == 1.0
    assert rows[0]["llm_calls"] == 2
