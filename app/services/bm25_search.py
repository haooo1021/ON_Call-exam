import math

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # pragma: no cover - exercised only in incomplete local envs
    class BM25Okapi:
        def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75):
            self.corpus = corpus
            self.k1 = k1
            self.b = b
            self.avgdl = sum(len(doc) for doc in corpus) / len(corpus) if corpus else 0.0
            self.doc_freqs: list[dict[str, int]] = []
            document_frequency: dict[str, int] = {}
            for doc in corpus:
                freqs: dict[str, int] = {}
                for token in doc:
                    freqs[token] = freqs.get(token, 0) + 1
                self.doc_freqs.append(freqs)
                for token in freqs:
                    document_frequency[token] = document_frequency.get(token, 0) + 1
            total = len(corpus)
            self.idf = {
                token: math.log(1 + (total - freq + 0.5) / (freq + 0.5))
                for token, freq in document_frequency.items()
            }

        def get_scores(self, query_tokens: list[str]) -> list[float]:
            scores: list[float] = []
            for doc, freqs in zip(self.corpus, self.doc_freqs):
                doc_len = len(doc)
                score = 0.0
                for token in query_tokens:
                    freq = freqs.get(token, 0)
                    if not freq:
                        continue
                    denom = freq + self.k1 * (1 - self.b + self.b * doc_len / (self.avgdl or 1))
                    score += self.idf.get(token, 0.0) * (freq * (self.k1 + 1) / denom)
                scores.append(score)
            return scores

from app.schemas import BM25ChunkResult, Chunk, Document, SearchResult
from app.services.snippet import make_snippet
from app.services.tokenizer import tokenize


class BM25SearchService:
    def __init__(self):
        self.documents: list[Document] = []
        self.doc_bm25: BM25Okapi | None = None
        self.chunks: list[Chunk] = []
        self.chunk_bm25: BM25Okapi | None = None

    def build_documents(self, documents: list[Document]) -> None:
        self.documents = documents
        corpus = [tokenize(f"{doc.title} {doc.text}") for doc in documents]
        self.doc_bm25 = BM25Okapi(corpus) if corpus else None

    def build_chunks(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        corpus = [tokenize(f"{chunk.title} {chunk.heading_path} {chunk.text}") for chunk in chunks]
        self.chunk_bm25 = BM25Okapi(corpus) if corpus else None

    def rebuild(self, documents: list[Document], chunks: list[Chunk]) -> None:
        self.build_documents(documents)
        self.build_chunks(chunks)

    def search_documents(self, query: str, top_k: int = 10) -> list[SearchResult]:
        query = query.strip()
        if not query or not self.doc_bm25:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        raw_scores = self.doc_bm25.get_scores(query_tokens)
        query_lower = query.lower()
        scores = [
            float(score) + f"{doc.title} {doc.text}".lower().count(query_lower) * 0.2
            for score, doc in zip(raw_scores, self.documents)
        ]
        results: list[SearchResult] = []
        for idx in sorted(range(len(scores)), key=lambda item: scores[item], reverse=True):
            score = float(scores[idx])
            doc = self.documents[idx]
            if score <= 0 and query_lower not in doc.text.lower() and query_lower not in doc.title.lower():
                continue
            results.append(
                SearchResult(
                    id=doc.id,
                    filename=doc.filename,
                    title=doc.title,
                    snippet=make_snippet(doc.text, query),
                    score=score,
                )
            )
            if len(results) >= top_k:
                break
        return results

    def search_chunks(self, query: str, top_k: int = 20) -> list[BM25ChunkResult]:
        query = query.strip()
        if not query or not self.chunk_bm25:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        raw_scores = self.chunk_bm25.get_scores(query_tokens)
        query_lower = query.lower()
        scores = [
            float(score) + f"{chunk.title} {chunk.heading_path} {chunk.text}".lower().count(query_lower) * 0.2
            for score, chunk in zip(raw_scores, self.chunks)
        ]
        results: list[BM25ChunkResult] = []
        for idx in sorted(range(len(scores)), key=lambda item: scores[item], reverse=True):
            score = float(scores[idx])
            chunk = self.chunks[idx]
            if score <= 0 and query_lower not in chunk.text.lower():
                continue
            results.append(BM25ChunkResult(**chunk.model_dump(), bm25_score=score))
            if len(results) >= top_k:
                break
        return results


bm25_service = BM25SearchService()
