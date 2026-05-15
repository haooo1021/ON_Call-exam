from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.config import settings
from app.schemas import ChunkSearchResponse, ChunkSearchResult
from app.services.embedding_client import DashScopeEmbeddingClient
from app.services.snippet import make_snippet
from app.services.vector_search import MilvusLiteSearchService
from app.services.document_loader import store

router = APIRouter(prefix="/v2", tags=["v2"])
templates = Jinja2Templates(directory="app/templates")
vector_service: MilvusLiteSearchService | None = None


@router.get("", response_class=HTMLResponse)
async def page(request: Request):
    return templates.TemplateResponse(request, "v2.html")


async def get_vector_service() -> MilvusLiteSearchService:
    global vector_service
    if not settings.dashscope_api_key:
        raise HTTPException(status_code=503, detail="DASHSCOPE_API_KEY is required for /v2 semantic search")
    if vector_service is None or not vector_service.ready:
        client = DashScopeEmbeddingClient(
            api_key=settings.dashscope_api_key,
            model=settings.embedding_model,
            dimension=settings.embedding_dim,
            output_type=settings.embedding_output_type,
        )
        service = MilvusLiteSearchService(
            uri=settings.milvus_uri,
            collection_name=settings.milvus_collection,
            embedding_client=client,
            dimension=settings.embedding_dim,
        )
        await service.build(store.chunks)
        vector_service = service
    return vector_service


@router.get("/search", response_model=ChunkSearchResponse)
async def search(q: str = ""):
    if not q.strip():
        return ChunkSearchResponse(query=q, results=[])
    try:
        service = await get_vector_service()
        results = await service.search(q, top_k=settings.vector_top_k)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return ChunkSearchResponse(
        query=q,
        results=[
            ChunkSearchResult(
                chunk_id=item.chunk_id,
                doc_id=item.doc_id,
                filename=item.filename,
                title=item.title,
                heading_path=item.heading_path,
                snippet=make_snippet(item.text, q),
                score=item.vector_score,
            )
            for item in results
        ],
    )
