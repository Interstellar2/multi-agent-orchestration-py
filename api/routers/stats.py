"""LLM 调用三维度统计端点（tenant / workflow / model）"""
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Query

from core.llm.stats import DIMENSIONS, aggregate, load_jsonl_records

router = APIRouter()

DEFAULT_LOG_PATH = "logs/llm_calls.jsonl"


@router.get("/stats")
async def get_stats(
    by: str = Query(default="model", description="聚合维度"),
    path: Optional[str] = Query(default=None, description="记录文件路径（默认 logs/llm_calls.jsonl）"),
    limit: int = Query(default=50, description="返回分组数上限"),
):
    """
    按维度聚合 LLM 调用记录。

    维度: model | mode | step | tenant | session | workflow
    每组指标: 调用数、总/平均/p95 耗时、token 总量、估算成本、错误数。
    记录文件无数据时返回空列表。
    """
    if by not in DIMENSIONS:
        return {"error": f"未知维度: {by}", "available": list(DIMENSIONS.keys())}
    log_path = path or DEFAULT_LOG_PATH
    if not Path(log_path).exists():
        return {"by": by, "path": log_path, "groups": [], "hint": "记录文件不存在（服务重启后或尚未配置 JsonlSink）"}
    records = load_jsonl_records(log_path)
    groups = aggregate(records, by=by)[:limit]
    return {
        "by": by,
        "path": log_path,
        "total_records": len(records),
        "groups": groups,
    }
