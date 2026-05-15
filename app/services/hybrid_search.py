from app.config import settings
from app.services.rrf import collect_candidate_files, rrf_fusion


class HybridSearchService:
    def __init__(self, bm25_service, vector_service):
        self.bm25_service = bm25_service
        self.vector_service = vector_service

    async def search(self, query: str):
        bm25_results = self.bm25_service.search_chunks(query, top_k=settings.bm25_top_k)
        vector_results = await self.vector_service.search(query, top_k=settings.vector_top_k)
        return rrf_fusion(bm25_results, vector_results, rrf_k=settings.rrf_k, top_k=settings.final_top_k)


__all__ = ["HybridSearchService", "collect_candidate_files"]
