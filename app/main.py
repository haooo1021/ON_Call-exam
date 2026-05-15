from fastapi import FastAPI

from app.config import settings
from app.routers import v1, v2, v3
from app.services.bm25_search import bm25_service
from app.services.document_loader import store


def create_app() -> FastAPI:
    settings.runtime_path.mkdir(parents=True, exist_ok=True)
    store.load()
    bm25_service.rebuild(store.documents, store.chunks)

    application = FastAPI(title=settings.app_name)
    application.include_router(v1.router)
    application.include_router(v2.router)
    application.include_router(v3.router)

    @application.get("/")
    async def root():
        return {"name": settings.app_name, "routes": ["/v1", "/v2", "/v3"]}

    return application


app = create_app()
