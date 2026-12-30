"""
多 Agent 模式 vs 单主循环 + Skills 模式 —— 对比评测

对应 Anthropic《When to fold subagents into the main agent loop》的验证方法：
同一批问题、同一模型，分别跑过多 Agent 编排（intent / semantic / supervisor）
和折叠后的单主循环（single_loop），对比法域命中率、端到端延迟、LLM 调用次数和输出规模。

指标:
  - 法域覆盖率: 实际路由/检索到的法域 ∩ 期望法域 / 期望法域数（跨法域问题按覆盖比例计）
  - 耗时:       端到端 wall time（含路由 LLM 调用、RAG 检索、生成）
  - llm_calls:  LLM 调用次数（core.llm.observability 埋点统计，非估算）
  - 检索次数:   RAG 检索（retrieval/search 工具事件）次数
  - 输出长度:   最终回答字符数

用法:
    python scripts/benchmark.py                        # 默认 qwen-flash，跑全部模式
    python scripts/benchmark.py --modes single_loop semantic --model bailian-qwen-max
    python scripts/benchmark.py --out results.json     # 结果同时落盘

注意:
  - 需要 .env 中配置好 LLM API Key；RAG 依赖 ES（未启动时检索为空但不中断，
    此时对比的是"无检索"基线，结果仅供延迟参考）
  - 不同模式共享同一模型与 RAG 检索器，保证对比公平
"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set

# 允许从项目根目录直接运行: python scripts/benchmark.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.llm.model_type import ModelType
from core.llm.observability import JsonlSink, configure_sink
from domains.hk_law.main import HKLawSystem
from domains.hk_law.results import AskResult

# ---------------------------------------------------------------------------
# 评测集：标注期望法域（单法域 + 跨法域）
# ---------------------------------------------------------------------------

TEST_CASES = [
    {
        "query": "我在公司工作了3年，今天被老板突然解雇，没有给任何通知，我可以追讨什么赔偿？",
        "expected": {"employment"},
    },
    {
        "query": "我的邻居经常在半夜制造噪音，我可以报警吗？这属于刑事罪行吗？",
        "expected": {"criminal", "civil"},
    },
    {
        "query": "我被公司解雇，同时公司还欠我两个月工资，我该怎么办？",
        "expected": {"employment", "company"},
    },
    {
        "query": "我想注册一家有限公司，作为董事我需要承担什么法律责任？",
        "expected": {"company"},
    },
    {
        "query": " landlord 不肯退回按金，还反告我损坏家具，怎么办？",
        "expected": {"property", "civil"},
    },
    {
        "query": "公司大股东挪用公司资金，小股东可以怎样追究？",
        "expected": {"company", "civil"},
    },
    {
        "query": "我在工地受伤，雇主不肯赔偿，有哪些途径可以追讨？",
        "expected": {"employment"},
    },
]

ALL_MODES = ["intent", "semantic", "supervisor", "single_loop"]


# ---------------------------------------------------------------------------
# 单次运行
# ---------------------------------------------------------------------------

async def run_one(system, mode: str, query: str) -> Dict:
    """跑一次问答，收集指标（system 只需实现 ask(query, mode, event_callback)）。"""
    events: List[Dict] = []

    async def on_event(evt: Dict) -> None:
        events.append(evt)

    start = time.perf_counter()
    try:
        result: AskResult = await system.ask(query, mode=mode, event_callback=on_event)
        error = None
    except Exception as exc:  # 单题失败不中断整轮评测
        result = None
        error = str(exc)
    elapsed = time.perf_counter() - start

    retrieval_count = sum(1 for e in events if e["type"] == "retrieval")
    # single_loop 模式的检索以 search_legal_knowledge 工具调用体现
    search_tool_count = sum(
        1 for e in events
        if e["type"] == "tool_call" and e["data"].get("tool") == "search_legal_knowledge"
    )
    tool_call_count = sum(1 for e in events if e["type"] == "tool_call")

    row = {
        "mode": mode,
        "query": query,
        "elapsed_s": round(elapsed, 2),
        "output_len": len(result.output) if result else 0,
        "hit_domains": result.hit_domains if result else [],
        "retrieval_count": retrieval_count + search_tool_count,
        "tool_call_count": tool_call_count,
        "llm_calls": result.metrics.get("llm_calls", 0) if result else 0,
        "error": error,
    }
    return row


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

async def benchmark(
    model_type: Optional[ModelType],
    modes: List[str],
    cases: Optional[List[Dict]] = None,
    system_factory: Optional[Callable] = None,
) -> List[Dict]:
    """
    跑全量对比。system_factory 可注入（测试用），默认创建真实 HKLawSystem。
    """
    cases = cases or TEST_CASES
    if system_factory is None:
        system_factory = lambda mt: HKLawSystem(model_type=mt)  # noqa: E731

    rows: List[Dict] = []
    for mode in modes:
        system = system_factory(model_type)  # 每模式独立实例，避免状态串扰
        for case in cases:
            row = await run_one(system, mode, case["query"])
            row["expected_domains"] = sorted(case["expected"])
            expected: Set[str] = case["expected"]
            hit = set(row["hit_domains"])
            row["domain_coverage"] = round(len(expected & hit) / len(expected), 2) if expected else 1.0
            rows.append(row)
            flag = "✓" if row["error"] is None else "✗"
            print(
                f"{flag} [{mode:<12}] coverage={row['domain_coverage']:.2f} "
                f"time={row['elapsed_s']:>6.2f}s llm={row['llm_calls']} "
                f"out={row['output_len']:>5}ch hit={row['hit_domains']} | "
                f"{case['query'][:30]}..."
                + (f" ERROR: {row['error']}" if row["error"] else "")
            )
    return rows


def summarize(rows: List[Dict], modes: List[str]) -> None:
    print("\n" + "=" * 88)
    print(f"{'模式':<14}{'平均覆盖率':>10}{'平均耗时(s)':>12}{'LLM调用':>8}"
          f"{'平均输出(ch)':>14}{'平均检索':>10}")
    print("-" * 88)
    for mode in modes:
        sub = [r for r in rows if r["mode"] == mode and r["error"] is None]
        if not sub:
            print(f"{mode:<14}（全部失败）")
            continue
        n = len(sub)
        print(
            f"{mode:<14}{sum(r['domain_coverage'] for r in sub) / n:>10.2f}"
            f"{sum(r['elapsed_s'] for r in sub) / n:>12.2f}"
            f"{sum(r['llm_calls'] for r in sub) / n:>8.1f}"
            f"{sum(r['output_len'] for r in sub) / n:>14.0f}"
            f"{sum(r['retrieval_count'] for r in sub) / n:>10.1f}"
        )
    print("=" * 88)


def main() -> None:
    parser = argparse.ArgumentParser(description="多 Agent vs 单主循环+Skills 对比评测")
    parser.add_argument(
        "--model", default="bailian-qwen3.5-flash",
        help="模型别名（见 core/llm/model_type.py），默认 bailian-qwen3.5-flash",
    )
    parser.add_argument(
        "--modes", nargs="+", default=ALL_MODES, choices=ALL_MODES,
        help="要对比的模式，默认全部",
    )
    parser.add_argument("--out", default=None, help="结果 JSON 输出路径（可选）")
    args = parser.parse_args()

    try:
        model_type = ModelType(args.model)
    except ValueError:
        print(f"未知模型别名: {args.model}，可用: {[m.value for m in ModelType]}")
        sys.exit(1)

    print(f"模型: {model_type.value} | 模式: {args.modes} | 题目数: {len(TEST_CASES)}")
    # benchmark 产生的调用记录同样落盘，供 /api/stats 三维度统计
    configure_sink(JsonlSink("logs/llm_calls.jsonl"))
    rows = asyncio.run(benchmark(model_type, args.modes))
    summarize(rows, args.modes)

    if args.out:
        Path(args.out).write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\n结果已保存: {args.out}")


if __name__ == "__main__":
    main()
