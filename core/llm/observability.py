"""
LLM 调用观测（P4 + 三维度扩展）

三个统计维度：
  - model:    模型名 + token 数 + 成本 + 错误 + 首 token 延迟（TTFT）
  - workflow: 一次 DomainSystem.ask() = 一个 workflow_run（workflow_id + mode），
              内部按 step（classify / analyze / coordinate / answer...）打标
  - tenant:   调用方标识（Web/API 传入，缺省 "default"）

持久化：record_llm_calls(sink=...) 退出时把记录写入 Sink；
默认 Sink 由 configure_sink() 全局配置（API 启动时配置 JsonlSink）。

用法:
    from core.llm.observability import (
        record_llm_calls, workflow_context, step_context, configure_sink, JsonlSink,
    )

    configure_sink(JsonlSink("logs/llm_calls.jsonl"))   # 进程启动时一次

    with workflow_context(workflow_id="abc", mode="intent",
                          session_id="s1", tenant_id="tenant-a"):
        with step_context("classify"):
            ...  # 期间产生的 LLM 调用自动带上全部维度标签
"""
import contextvars
import json
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from core.llm.pricing import estimate_cost


# ---------------------------------------------------------------------------
# 记录与上下文
# ---------------------------------------------------------------------------

@dataclass
class CallRecord:
    """单次 LLM 调用记录（三维度打标）。"""

    model_name: str
    kind: str                      # "chat" | "stream" | "structured"
    latency_ms: float
    # model 维度
    input_chars: int = 0
    output_chars: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    tokens_estimated: bool = False  # token 来自真实 usage 还是缺失（缺失不估算成本）
    cost: float = 0.0               # 估算成本（元），无真实 token 时为 0
    error: Optional[str] = None
    ttft_ms: Optional[float] = None  # stream 首 token 延迟
    # workflow / tenant 维度
    workflow_id: Optional[str] = None
    mode: Optional[str] = None
    step: Optional[str] = None
    session_id: Optional[str] = None
    tenant_id: str = "default"
    ts: float = 0.0                 # 时间戳（time.time）

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ObservabilityContext:
    """随调用传播的观测上下文（contextvar 持有）"""

    workflow_id: Optional[str] = None
    mode: Optional[str] = None
    step: Optional[str] = None
    session_id: Optional[str] = None
    tenant_id: str = "default"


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
_current_context: contextvars.ContextVar[ObservabilityContext] = contextvars.ContextVar(
    "llm_observability_context", default=ObservabilityContext()
)


def get_current_recorder() -> Optional[CallRecorder]:
    return _current_recorder.get()


def get_current_context() -> ObservabilityContext:
    return _current_context.get()


class record_llm_calls:
    """启用 LLM 调用记录的上下文管理器（可嵌套；退出时写入 sink，异常也写入）。"""

    def __init__(self, sink: "Optional[RecordSink]" = None) -> None:
        self.recorder = CallRecorder()
        # 未显式指定 sink 时使用进程级默认 sink（configure_sink 配置，可能为 None）
        self._sink = sink if sink is not None else get_default_sink()
        self._token: Optional[contextvars.Token] = None

    def __enter__(self) -> CallRecorder:
        self._token = _current_recorder.set(self.recorder)
        return self.recorder

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if self._token is not None:
            _current_recorder.reset(self._token)
        if self._sink is not None and self.recorder.records:
            try:
                self._sink.write(self.recorder.records)
            except Exception:
                pass  # 观测不能影响主流程
        return False


@contextmanager
def workflow_context(
    workflow_id: Optional[str] = None,
    mode: Optional[str] = None,
    session_id: Optional[str] = None,
    tenant_id: Optional[str] = None,
) -> Iterator[None]:
    """设置 workflow / tenant 维度上下文（保留未覆盖字段与已有 step）。"""
    prev = _current_context.get()
    ctx = ObservabilityContext(
        workflow_id=workflow_id if workflow_id is not None else prev.workflow_id,
        mode=mode if mode is not None else prev.mode,
        step=prev.step,
        session_id=session_id if session_id is not None else prev.session_id,
        tenant_id=tenant_id if tenant_id is not None else prev.tenant_id,
    )
    token = _current_context.set(ctx)
    try:
        yield
    finally:
        _current_context.reset(token)


@contextmanager
def step_context(step: str) -> Iterator[None]:
    """设置当前步骤标签（如 classify / analyze / coordinate / answer）。"""
    prev = _current_context.get()
    ctx = ObservabilityContext(
        workflow_id=prev.workflow_id,
        mode=prev.mode,
        step=step,
        session_id=prev.session_id,
        tenant_id=prev.tenant_id,
    )
    token = _current_context.set(ctx)
    try:
        yield
    finally:
        _current_context.reset(token)


# ---------------------------------------------------------------------------
# Sink：记录持久化
# ---------------------------------------------------------------------------

class RecordSink(ABC):
    """记录持久化接口"""

    @abstractmethod
    def write(self, records: List[CallRecord]) -> None:
        ...


class InMemorySink(RecordSink):
    """内存 Sink（测试用）"""

    def __init__(self) -> None:
        self.records: List[CallRecord] = []

    def write(self, records: List[CallRecord]) -> None:
        self.records.extend(records)


class JsonlSink(RecordSink):
    """追加写入 JSONL 文件（零依赖；后续可平滑升级 PostgresSink）"""

    def __init__(self, path: str) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def path(self) -> Path:
        return self._path

    def write(self, records: List[CallRecord]) -> None:
        with self._path.open("a", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")


_default_sink: Optional[RecordSink] = None


def configure_sink(sink: Optional[RecordSink]) -> None:
    """配置进程级默认 Sink（API 启动时调用一次；None 表示不落盘）"""
    global _default_sink
    _default_sink = sink


def get_default_sink() -> Optional[RecordSink]:
    return _default_sink


# ---------------------------------------------------------------------------
# 模型包装：透明埋点
# ---------------------------------------------------------------------------

def _messages_chars(messages) -> int:
    try:
        return sum(len(str(getattr(m, "content", m))) for m in messages)
    except TypeError:
        return 0


def _extract_usage(result) -> tuple:
    """从 langchain 响应解析 token 用量；缺失返回 (0, 0)。"""
    meta = getattr(result, "usage_metadata", None)
    if isinstance(meta, dict):
        return int(meta.get("input_tokens") or 0), int(meta.get("output_tokens") or 0)
    return 0, 0


def _stamp(record: CallRecord) -> None:
    """把当前上下文维度拍进记录并补时间戳"""
    ctx = _current_context.get()
    record.workflow_id = ctx.workflow_id
    record.mode = ctx.mode
    record.step = ctx.step
    record.session_id = ctx.session_id
    record.tenant_id = ctx.tenant_id
    record.ts = time.time()


def _finish_record(record: CallRecord, input_msgs, output_text: str,
                   usage: tuple = (0, 0)) -> None:
    record.input_chars = _messages_chars(input_msgs)
    record.output_chars = len(output_text or "")
    record.input_tokens, record.output_tokens = usage
    record.tokens_estimated = False  # 仅接受真实 usage；缺失时保持 0 且不估成本
    record.cost = estimate_cost(record.model_name, *usage)
    _stamp(record)


class _RecordingRunnable:
    """包裹 with_structured_output 返回的可调用对象"""

    def __init__(self, inner, model_name: str):
        self._inner = inner
        self._model_name = model_name

    async def ainvoke(self, input, config=None, **kwargs):
        recorder = get_current_recorder()
        if recorder is None:
            return await self._inner.ainvoke(input, config=config, **kwargs)
        record = CallRecord(model_name=self._model_name, kind="structured", latency_ms=0.0)
        msgs = input if isinstance(input, list) else [input]
        start = time.perf_counter()
        try:
            result = await self._inner.ainvoke(input, config=config, **kwargs)
            record.latency_ms = (time.perf_counter() - start) * 1000
            _finish_record(record, msgs, str(result), _extract_usage(result))
            return result
        except Exception as exc:
            record.latency_ms = (time.perf_counter() - start) * 1000
            record.error = str(exc)[:300]
            record.input_chars = _messages_chars(msgs)
            _stamp(record)
            recorder.records.append(record)
            raise
        finally:
            if record.error is None:
                recorder.records.append(record)


class RecordingChatModel:
    """透明包裹 BaseChatModel：默认零开销透传，记录上下文开启时埋点。"""

    def __init__(self, inner, model_name: str):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_model_name", model_name)

    async def ainvoke(self, input, config=None, **kwargs):
        recorder = get_current_recorder()
        if recorder is None:
            return await self._inner.ainvoke(input, config=config, **kwargs)
        record = CallRecord(model_name=self._model_name, kind="chat", latency_ms=0.0)
        msgs = input if isinstance(input, list) else [input]
        start = time.perf_counter()
        try:
            result = await self._inner.ainvoke(input, config=config, **kwargs)
            record.latency_ms = (time.perf_counter() - start) * 1000
            _finish_record(record, msgs, str(getattr(result, "content", result) or ""),
                            _extract_usage(result))
            recorder.records.append(record)
            return result
        except Exception as exc:
            record.latency_ms = (time.perf_counter() - start) * 1000
            record.error = str(exc)[:300]
            record.input_chars = _messages_chars(msgs)
            _stamp(record)
            recorder.records.append(record)
            raise

    async def astream(self, input, config=None, **kwargs):
        recorder = get_current_recorder()
        if recorder is None:
            async for chunk in self._inner.astream(input, config=config, **kwargs):
                yield chunk
            return
        record = CallRecord(model_name=self._model_name, kind="stream", latency_ms=0.0)
        msgs = input if isinstance(input, list) else [input]
        start = time.perf_counter()
        ttft: Optional[float] = None
        out_chars = 0
        usage = (0, 0)
        try:
            async for chunk in self._inner.astream(input, config=config, **kwargs):
                if ttft is None:
                    ttft = (time.perf_counter() - start) * 1000
                out_chars += len(str(getattr(chunk, "content", chunk) or ""))
                u = _extract_usage(chunk)
                if u != (0, 0):
                    usage = u
                yield chunk
            record.latency_ms = (time.perf_counter() - start) * 1000
            record.ttft_ms = ttft if ttft is not None else 0.0
            _finish_record(record, msgs, " " * out_chars, usage)
            recorder.records.append(record)
        except Exception as exc:
            record.latency_ms = (time.perf_counter() - start) * 1000
            record.error = str(exc)[:300]
            record.input_chars = _messages_chars(msgs)
            _stamp(record)
            recorder.records.append(record)
            raise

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
