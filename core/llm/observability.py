"""
LLM 调用观测（P4）

轻量埋点：通过 contextvar 控制开启，包裹在 llm_factory 返回的模型外，
自动记录每次调用的模型名、调用类型、耗时与文本量（token 计数依赖供应商
usage 返回，缺失时以字符数作代理指标）。

用法:
    from core.llm.observability import record_llm_calls, wrap_llm

    with record_llm_calls() as rec:
        result = await system.ask(...)
    print(len(rec.records), rec.total_latency_ms)

    # 框架内部：llm_factory.get_model 返回的模型已自动包裹
"""
import contextvars
import time
from dataclasses import dataclass, field
from typing import Any, List, Optional


@dataclass
class CallRecord:
    """单次 LLM 调用记录"""

    model_name: str
    kind: str            # "chat" | "stream" | "structured"
    latency_ms: float
    input_chars: int = 0
    output_chars: int = 0


@dataclass
class CallRecorder:
    """一次记录会话中收集到的调用列表"""

    records: List[CallRecord] = field(default_factory=list)

    @property
    def total_latency_ms(self) -> float:
        return sum(r.latency_ms for r in self.records)

    @property
    def total_input_chars(self) -> int:
        return sum(r.input_chars for r in self.records)

    @property
    def total_output_chars(self) -> int:
        return sum(r.output_chars for r in self.records)


_current_recorder: contextvars.ContextVar[Optional[CallRecorder]] = contextvars.ContextVar(
    "llm_call_recorder", default=None
)


def get_current_recorder() -> Optional[CallRecorder]:
    """当前线程/协程上下文中的记录器（未开启时为 None）"""
    return _current_recorder.get()


class record_llm_calls:
    """启用 LLM 调用记录的上下文管理器（可嵌套，内外互不影响）。"""

    def __init__(self) -> None:
        self.recorder = CallRecorder()
        self._token: Optional[contextvars.Token] = None

    def __enter__(self) -> CallRecorder:
        self._token = _current_recorder.set(self.recorder)
        return self.recorder

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if self._token is not None:
            _current_recorder.reset(self._token)
        return False


def _messages_chars(messages) -> int:
    try:
        return sum(len(str(getattr(m, "content", m))) for m in messages)
    except TypeError:
        return 0


class _RecordingRunnable:
    """包裹 with_structured_output 返回的可调用对象"""

    def __init__(self, inner, model_name: str):
        self._inner = inner
        self._model_name = model_name

    async def ainvoke(self, input, config=None, **kwargs):
        recorder = get_current_recorder()
        if recorder is None:
            return await self._inner.ainvoke(input, config=config, **kwargs)
        start = time.perf_counter()
        result = await self._inner.ainvoke(input, config=config, **kwargs)
        latency = (time.perf_counter() - start) * 1000
        recorder.records.append(CallRecord(
            model_name=self._model_name,
            kind="structured",
            latency_ms=latency,
            input_chars=_messages_chars(input if isinstance(input, list) else [input]),
            output_chars=len(str(result)),
        ))
        return result


class RecordingChatModel:
    """透明包裹 BaseChatModel：默认零开销透传，记录上下文开启时埋点。"""

    def __init__(self, inner, model_name: str):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_model_name", model_name)

    async def ainvoke(self, input, config=None, **kwargs):
        recorder = get_current_recorder()
        if recorder is None:
            return await self._inner.ainvoke(input, config=config, **kwargs)
        start = time.perf_counter()
        result = await self._inner.ainvoke(input, config=config, **kwargs)
        latency = (time.perf_counter() - start) * 1000
        recorder.records.append(CallRecord(
            model_name=self._model_name,
            kind="chat",
            latency_ms=latency,
            input_chars=_messages_chars(input if isinstance(input, list) else [input]),
            output_chars=len(str(getattr(result, "content", result) or "")),
        ))
        return result

    async def astream(self, input, config=None, **kwargs):
        recorder = get_current_recorder()
        if recorder is None:
            async for chunk in self._inner.astream(input, config=config, **kwargs):
                yield chunk
            return
        start = time.perf_counter()
        out_chars = 0
        async for chunk in self._inner.astream(input, config=config, **kwargs):
            out_chars += len(str(getattr(chunk, "content", chunk) or ""))
            yield chunk
        latency = (time.perf_counter() - start) * 1000
        recorder.records.append(CallRecord(
            model_name=self._model_name,
            kind="stream",
            latency_ms=latency,
            input_chars=_messages_chars(input if isinstance(input, list) else [input]),
            output_chars=out_chars,
        ))

    def with_structured_output(self, schema, **kwargs):
        inner = self._inner.with_structured_output(schema, **kwargs)
        return _RecordingRunnable(inner, self._model_name)

    def __getattr__(self, item: str) -> Any:
        return getattr(object.__getattribute__(self, "_inner"), item)


def wrap_llm(llm, model_name: str):
    """包裹模型；幂等（重复包裹返回原包装）。"""
    if isinstance(llm, RecordingChatModel):
        return llm
    return RecordingChatModel(llm, model_name)
