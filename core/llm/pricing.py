"""
模型价格表（用于成本估算）

⚠️ 价格为参考估算值（元 / 百万 token），可能滞后于官方调价；
   可通过 register_price() 在运行时覆盖，或后续接入 config.yaml。
"""
from typing import Dict, Tuple

# (输入, 输出)，单位：元 / 1M tokens
_PRICES: Dict[str, Tuple[float, float]] = {
    # 百炼（估算值，以官方为准）
    "bailian-qwen-max": (2.5, 10.0),
    "bailian-qwen-plus": (0.8, 2.0),
    "bailian-qwen-turbo": (0.3, 0.6),
    "bailian-qwen3.5-plus": (0.8, 2.0),
    "bailian-qwen3.5-flash": (0.15, 0.6),
    # DeepSeek（估算值）
    "deepseek-chat": (1.0, 2.0),
    "deepseek-reasoner": (4.0, 16.0),
    # OpenAI（美元价换算，估算值）
    "openai-gpt-4o": (18.0, 72.0),
    "openai-gpt-4o-mini": (1.1, 4.4),
    "openai-gpt-4-turbo": (72.0, 216.0),
    "openai-gpt-3.5-turbo": (2.6, 3.5),
    # Kimi / OpenRouter 未收录 -> 成本记 0（见 estimate_cost 注释）
}


def register_price(model_name: str, input_per_m: float, output_per_m: float) -> None:
    """运行时覆盖/新增模型价格"""
    _PRICES[model_name] = (input_per_m, output_per_m)


def estimate_cost(model_name: str, input_tokens: int, output_tokens: int) -> float:
    """
    估算调用成本（元）。

    仅在拿到真实 token 数时计算；价格表未收录的模型返回 0（不瞎猜）。
    """
    prices = _PRICES.get(model_name)
    if not prices or input_tokens + output_tokens <= 0:
        return 0.0
    pin, pout = prices
    return (input_tokens * pin + output_tokens * pout) / 1_000_000
