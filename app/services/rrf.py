from app.schemas import BM25ChunkResult, FusedChunkResult, VectorChunkResult


def rrf_fusion(
    bm25_results: list[BM25ChunkResult],
    vector_results: list[VectorChunkResult],
    rrf_k: int = 60,
    top_k: int = 3,
) -> list[FusedChunkResult]:
    fused: dict[str, dict] = {}

    def ensure_base(item) -> dict:
        if item.chunk_id not in fused:
            fused[item.chunk_id] = {
                "chunk_id": item.chunk_id,
                "doc_id": item.doc_id,
                "filename": item.filename,
                "title": item.title,
                "heading_path": item.heading_path,
                "text": item.text,
                "rrf_score": 0.0,
                "from_bm25": False,
                "from_vector": False,
            }
        return fused[item.chunk_id]

    for rank, item in enumerate(bm25_results, start=1):
        row = ensure_base(item)
        row["rrf_score"] += 1.0 / (rrf_k + rank)
        row["rank_bm25"] = rank
        row["from_bm25"] = True
        row["bm25_score"] = item.bm25_score

    for rank, item in enumerate(vector_results, start=1):
        row = ensure_base(item)
        row["rrf_score"] += 1.0 / (rrf_k + rank)
        row["rank_vector"] = rank
        row["from_vector"] = True
        row["vector_score"] = item.vector_score

    return [
        FusedChunkResult(**row)
        for row in sorted(fused.values(), key=lambda item: item["rrf_score"], reverse=True)[:top_k]
    ]


def collect_candidate_files(top_chunks: list[FusedChunkResult], max_files: int = 3) -> list[str]:
    files: list[str] = []
    for chunk in top_chunks:
        if chunk.filename not in files:
            files.append(chunk.filename)
        if len(files) >= max_files:
            break
    return files
