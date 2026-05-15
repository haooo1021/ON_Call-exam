import asyncio
import json
from contextlib import suppress

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates

from app.agent.runner import run_agent
from app.config import settings
from app.routers.v2 import get_vector_service
from app.schemas import ChatRequest
from app.services.bm25_search import bm25_service
from app.services.hybrid_search import HybridSearchService

router = APIRouter(prefix="/v3", tags=["v3"])
templates = Jinja2Templates(directory="app/templates")


@router.get("", response_class=HTMLResponse)
async def page(request: Request):
    return templates.TemplateResponse(request, "v3.html")


async def _event_stream(payload: ChatRequest, request: Request | None = None):
    queue: asyncio.Queue = asyncio.Queue()
    try:
        vector_service = await get_vector_service()
        hybrid = HybridSearchService(bm25_service, vector_service)
    except HTTPException as exc:
        hybrid = None
        startup_error = exc.detail
    except Exception as exc:
        hybrid = None
        startup_error = str(exc)
    else:
        startup_error = None

    async def runner():
        if startup_error:
            from app.agent.events import emit, new_run_id

            run_id = new_run_id()
            await emit(queue, "agent_start", run_id, message="开始处理 On-Call 问题")
            await emit(queue, "error", run_id, error=str(startup_error))
            await emit(queue, "done", run_id, message="Agent 执行结束")
            return
        await run_agent(payload.message, queue, hybrid)

    task = asyncio.create_task(runner())
    try:
        while True:
            if request is not None and await request.is_disconnected():
                break
            try:
                event = await asyncio.wait_for(queue.get(), timeout=0.25)
            except asyncio.TimeoutError:
                continue
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            if event["type"] == "done":
                break
    finally:
        if not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


@router.post("/chat/stream")
async def chat_stream(payload: ChatRequest, request: Request):
    return StreamingResponse(_event_stream(payload, request), media_type="text/event-stream")


@router.post("/chat")
async def chat(payload: ChatRequest):
    events = []
    async for raw in _event_stream(payload):
        events.append(json.loads(raw.removeprefix("data: ").strip()))
    return {"events": events}
