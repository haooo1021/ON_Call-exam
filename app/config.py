from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = Field(default="oncall-assistant", alias="APP_NAME")
    data_dir: str = Field(default="./data", alias="DATA_DIR")
    runtime_dir: str = Field(default="./runtime", alias="RUNTIME_DIR")

    chunk_size: int = Field(default=600, alias="CHUNK_SIZE", ge=100, le=3000)
    chunk_overlap_ratio: float = Field(default=0.3, alias="CHUNK_OVERLAP_RATIO", ge=0.0, lt=0.8)
    min_chunk_size: int = Field(default=120, alias="MIN_CHUNK_SIZE", ge=20)

    bm25_top_k: int = Field(default=20, alias="BM25_TOP_K", ge=1, le=100)
    vector_top_k: int = Field(default=20, alias="VECTOR_TOP_K", ge=1, le=100)
    rrf_k: int = Field(default=60, alias="RRF_K", ge=1)
    final_top_k: int = Field(default=3, alias="FINAL_TOP_K", ge=1, le=20)
    max_agent_files: int = Field(default=3, alias="MAX_AGENT_FILES", ge=1, le=10)

    milvus_uri: str = Field(default="./runtime/oncall_milvus.db", alias="MILVUS_URI")
    milvus_collection: str = Field(default="sop_chunks", alias="MILVUS_COLLECTION")
    embedding_provider: str = Field(default="dashscope", alias="EMBEDDING_PROVIDER")
    dashscope_api_key: str | None = Field(default=None, alias="DASHSCOPE_API_KEY")
    embedding_model: str = Field(default="text-embedding-v4", alias="EMBEDDING_MODEL")
    embedding_dim: int = Field(default=1024, alias="EMBEDDING_DIM", ge=1)
    embedding_output_type: str = Field(default="dense", alias="EMBEDDING_OUTPUT_TYPE")

    llm_provider: str = Field(default="dashscope", alias="LLM_PROVIDER")
    llm_api_key: str | None = Field(default=None, alias="LLM_API_KEY")
    llm_base_url: str | None = Field(default=None, alias="LLM_BASE_URL")
    llm_model: str = Field(default="qwen-max", alias="LLM_MODEL")

    agent_timeout_seconds: int = Field(default=60, alias="AGENT_TIMEOUT_SECONDS", ge=5, le=300)

    @model_validator(mode="after")
    def validate_chunk_params(self):
        if int(self.chunk_size * self.chunk_overlap_ratio) >= self.chunk_size:
            raise ValueError("chunk overlap cannot be greater than or equal to chunk_size")
        if self.min_chunk_size >= self.chunk_size:
            raise ValueError("MIN_CHUNK_SIZE must be smaller than CHUNK_SIZE")
        return self

    @property
    def data_path(self) -> Path:
        return Path(self.data_dir)

    @property
    def runtime_path(self) -> Path:
        return Path(self.runtime_dir)

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "populate_by_name": True,
        "extra": "ignore",
    }


settings = Settings()
