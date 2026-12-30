"""FastAPI 应用入口

启动方式:
    uvicorn api.main:app --reload --port 8000

或:
    python -m uvicorn api.main:app --reload --port 8000
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api.routers import chat, session, stats
from core.llm.observability import JsonlSink, configure_sink


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期事件"""
    # 启动时：配置 LLM 调用观测落盘（三维度统计的数据源）
    configure_sink(JsonlSink("logs/llm_calls.jsonl"))
    yield
    # 关闭时：清理资源


app = FastAPI(
    title="Multi-Agent API",
    description="香港法律多 Agent 系统 Web API（SSE 流式输出）",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS：允许前端独立开发时跨域访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat.router, prefix="/api", tags=["chat"])
app.include_router(session.router, prefix="/api", tags=["session"])
app.include_router(stats.router, prefix="/api", tags=["stats"])


@app.get("/health")
async def health():
    return {"status": "ok"}


# 前端静态资源（web/ 目录；必须在 API 路由之后注册，/api/* 优先匹配）
app.mount("/", StaticFiles(directory="web", html=True), name="web")
