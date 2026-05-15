import asyncio
from abc import ABC, abstractmethod


class EmbeddingClient(ABC):
    @abstractmethod
    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    @abstractmethod
    async def embed_query(self, text: str) -> list[float]:
        raise NotImplementedError


class DashScopeEmbeddingClient(EmbeddingClient):
    def __init__(self, api_key: str | None, model: str, dimension: int, output_type: str = "dense"):
        if not api_key:
            raise ValueError("DASHSCOPE_API_KEY is required for /v2 semantic search")
        self.api_key = api_key
        self.model = model
        self.dimension = dimension
        self.output_type = output_type

    async def _embed(self, texts: list[str], text_type: str) -> list[list[float]]:
        import dashscope

        def call():
            dashscope.api_key = self.api_key
            response = dashscope.TextEmbedding.call(
                model=self.model,
                input=texts,
                dimension=self.dimension,
                output_type=self.output_type,
                text_type=text_type,
            )
            if getattr(response, "status_code", 200) != 200:
                raise RuntimeError(f"DashScope embedding failed: {response}")
            output = response.output
            embeddings = output["embeddings"] if isinstance(output, dict) else output.embeddings
            return [item["embedding"] for item in embeddings]

        last_error: Exception | None = None
        for attempt in range(3):
            try:
                return await asyncio.to_thread(call)
            except Exception as exc:  # pragma: no cover - depends on external service
                last_error = exc
                await asyncio.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"DashScope embedding failed after retries: {last_error}")

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._embed(texts, text_type="document")

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self._embed([text], text_type="query")
        return vectors[0]
