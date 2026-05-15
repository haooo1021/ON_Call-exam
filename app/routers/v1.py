from fastapi import APIRouter, Request, status
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.config import settings
from app.schemas import DocumentCreateRequest, DocumentCreateResponse, SearchResponse
from app.services.bm25_search import bm25_service
from app.services.document_loader import store

router = APIRouter(prefix="/v1", tags=["v1"])
templates = Jinja2Templates(directory="app/templates")


@router.get("", response_class=HTMLResponse)
async def page(request: Request):
    return templates.TemplateResponse(request, "v1.html")


@router.post("/documents", response_model=DocumentCreateResponse, status_code=status.HTTP_201_CREATED)
async def create_document(payload: DocumentCreateRequest):
    document = store.add_document(payload.id, payload.html)
    bm25_service.rebuild(store.documents, store.chunks)
    return DocumentCreateResponse(id=document.id, title=document.title)


@router.get("/search", response_model=SearchResponse)
async def search(q: str = ""):
    results = bm25_service.search_documents(q, top_k=settings.bm25_top_k)
    return SearchResponse(query=q, results=results)
