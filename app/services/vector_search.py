import os
from pathlib import Path

from app.schemas import Chunk, VectorChunkResult


def _import_milvus_client():
    saved_env = {
        key: os.environ.get(key)
        for key in ["MILVUS_URI", "MILVUS_DEFAULT_CONNECTION"]
    }
    os.environ["MILVUS_URI"] = ""
    os.environ["MILVUS_DEFAULT_CONNECTION"] = ""
    try:
        from pymilvus import MilvusClient
    finally:
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return MilvusClient


class MilvusLiteSearchService:
    def __init__(self, uri: str, collection_name: str, embedding_client, dimension: int):
        self.uri = uri
        self.collection_name = collection_name
        self.embedding_client = embedding_client
        self.dimension = dimension
        self.ready = False
        self._client = None

    @property
    def client(self):
        if self._client is None:
            MilvusClient = _import_milvus_client()

            Path(self.uri).parent.mkdir(parents=True, exist_ok=True)
            self._client = MilvusClient(self.uri)
        return self._client

    def _create_collection(self) -> None:
        self.client.create_collection(
            collection_name=self.collection_name,
            dimension=self.dimension,
            primary_field_name="chunk_id",
            vector_field_name="embedding",
            metric_type="COSINE",
            auto_id=False,
            id_type="string",
            max_length=128,
        )

    def _load_collection(self) -> None:
        try:
            self.client.load_collection(collection_name=self.collection_name)
        except Exception:
            pass

    def _recreate_collection(self) -> None:
        if self.client.has_collection(self.collection_name):
            self.client.drop_collection(collection_name=self.collection_name)
        self._create_collection()

    async def build(self, chunks: list[Chunk], force_rebuild: bool = False) -> None:
        if force_rebuild:
            self._recreate_collection()
        elif not self.client.has_collection(self.collection_name):
            self._create_collection()
            force_rebuild = True
        else:
            self._load_collection()
        if not chunks:
            self.ready = True
            return
        try:
            existing = self.client.query(
                collection_name=self.collection_name,
                filter="chunk_id != ''",
                output_fields=["chunk_id"],
                limit=1,
            )
        except Exception as exc:
            if "released" in str(exc).lower():
                self._load_collection()
                existing = self.client.query(
                    collection_name=self.collection_name,
                    filter="chunk_id != ''",
                    output_fields=["chunk_id"],
                    limit=1,
                )
            else:
                self._recreate_collection()
                existing = []
                force_rebuild = True
        if existing and not force_rebuild:
            self.ready = True
            return
        batch_size = 10
        for offset in range(0, len(chunks), batch_size):
            batch = chunks[offset : offset + batch_size]
            vectors = await self.embedding_client.embed_documents([chunk.embedding_text for chunk in batch])
            rows = []
            for chunk, vector in zip(batch, vectors):
                rows.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "doc_id": chunk.doc_id,
                        "filename": chunk.filename,
                        "title": chunk.title,
                        "heading_path": chunk.heading_path,
                        "text": chunk.text,
                        "embedding": vector,
                    }
                )
            self.client.insert(collection_name=self.collection_name, data=rows)
        self.ready = True

    async def search(self, query: str, top_k: int = 20) -> list[VectorChunkResult]:
        if not self.ready:
            raise RuntimeError("Milvus Lite index is not ready")
        query_vector = await self.embedding_client.embed_query(query)
        self._load_collection()
        hits = self.client.search(
            collection_name=self.collection_name,
            data=[query_vector],
            limit=top_k,
            output_fields=["doc_id", "filename", "title", "heading_path", "text"],
        )
        results: list[VectorChunkResult] = []
        for hit in hits[0] if hits else []:
            entity = hit.get("entity", {})
            results.append(
                VectorChunkResult(
                    chunk_id=str(hit.get("id") or entity.get("chunk_id")),
                    doc_id=entity["doc_id"],
                    filename=entity["filename"],
                    title=entity["title"],
                    heading_path=entity["heading_path"],
                    text=entity["text"],
                    vector_score=float(hit.get("distance", 0.0)),
                )
            )
        return results
