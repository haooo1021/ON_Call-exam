from app.agent.events import emit, new_run_id
from app.agent.llm import OpenAICompatibleLLMClient
from app.agent.prompts import build_user_prompt
from app.agent.tools import readFile
from app.config import settings
from app.services.rrf import collect_candidate_files


def _summarize_chunks(chunks) -> str:
    lines = []
    for idx, chunk in enumerate(chunks, start=1):
        lines.append(f"{idx}. {chunk.filename} | {chunk.heading_path} | score={chunk.rrf_score:.4f}\n{chunk.text[:300]}")
    return "\n".join(lines)


async def run_agent(message: str, queue, hybrid_search_service, llm_client=None) -> None:
    run_id = new_run_id()
    await emit(queue, "agent_start", run_id, message="开始处理 On-Call 问题")
    try:
        if hybrid_search_service is None:
            raise RuntimeError("Hybrid search service is not available")
        await emit(queue, "status", run_id, message=f"正在执行 BM25 chunk 检索，topK={settings.bm25_top_k}")
        await emit(queue, "status", run_id, message=f"正在执行 Milvus Lite 语义检索，topK={settings.vector_top_k}")
        top_chunks = await hybrid_search_service.search(message)
        await emit(queue, "status", run_id, message=f"正在使用 RRF 融合排序，最终取 top{settings.final_top_k} chunks")
        candidate_files = collect_candidate_files(top_chunks, max_files=settings.max_agent_files)
        sop_sources: dict[str, str] = {}
        for fname in candidate_files:
            await emit(queue, "tool_call", run_id, tool="readFile", args={"fname": fname})
            content = readFile(fname)
            sop_sources[fname] = content
            await emit(queue, "tool_result", run_id, tool="readFile", result=f"已读取 {fname}")
        client = llm_client or OpenAICompatibleLLMClient()
        prompt = build_user_prompt(message, _summarize_chunks(top_chunks), sop_sources)
        async for delta in client.stream_answer(prompt):
            await emit(queue, "answer_delta", run_id, content=delta)
        await emit(queue, "answer_done", run_id, message="回答生成完成")
    except Exception as exc:
        await emit(queue, "error", run_id, error=str(exc))
    finally:
        await emit(queue, "done", run_id, message="Agent 执行结束")
