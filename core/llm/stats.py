"""
三维度聚合统计（model / workflow / tenant）

数据来源：JsonlSink 落盘的记录文件（或任意 CallRecord/dict 列表）。
API 层 /api/stats?by=xxx 与本模块共用同一套聚合逻辑。
"""
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List

from core.llm.observability import CallRecord

# 支持的聚合维度 -> 记录字段
DIMENSIONS = {
    "model": "model_name",
    "mode": "mode",
    "step": "step",
    "tenant": "tenant_id",
    "session": "session_id",
    "workflow": "workflow_id",
}


def load_jsonl_records(path: str) -> List[Dict[str, Any]]:
    """加载 JSONL 记录文件；文件不存在返回空列表。"""
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def aggregate(records: Iterable[Any], by: str) -> List[Dict[str, Any]]:
    """
    按维度分组聚合。

    Args:
        records: CallRecord 或 dict 列表
        by: model | mode | step | tenant | session | workflow

    Returns:
        每组一个 dict：key/calls/总与平均/p95 耗时/token 总量/成本/错误数，
        按调用数降序排列。缺失维度值的记录归入 "(unknown)"。
    """
    if by not in DIMENSIONS:
        raise ValueError(f"未知聚合维度: {by}，可用: {list(DIMENSIONS.keys())}")
    field = DIMENSIONS[by]

    groups: Dict[str, Dict[str, Any]] = {}
    for r in records:
        if isinstance(r, CallRecord):
            r = r.to_dict()
        key = str(r.get(field) or "(unknown)")
        g = groups.setdefault(key, {
            "key": key, "calls": 0, "total_latency_ms": 0.0, "errors": 0,
            "total_input_tokens": 0, "total_output_tokens": 0, "total_cost": 0.0,
            "_latencies": [],
        })
        g["calls"] += 1
        g["total_latency_ms"] += r.get("latency_ms") or 0.0
        g["_latencies"].append(r.get("latency_ms") or 0.0)
        g["total_input_tokens"] += r.get("input_tokens") or 0
        g["total_output_tokens"] += r.get("output_tokens") or 0
        g["total_cost"] += r.get("cost") or 0.0
        if r.get("error"):
            g["errors"] += 1

    result = []
    for g in groups.values():
        lat = sorted(g.pop("_latencies"))
        n = g["calls"]
        g["avg_latency_ms"] = round(g["total_latency_ms"] / n, 1) if n else 0.0
        g["p95_latency_ms"] = round(_percentile(lat, 0.95), 1)
        g["total_latency_ms"] = round(g["total_latency_ms"], 1)
        g["total_cost"] = round(g["total_cost"], 6)
        result.append(g)
    result.sort(key=lambda x: x["calls"], reverse=True)
    return result
