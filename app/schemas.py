import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Document(BaseModel):
    id: str = Field(..., min_length=1)
    filename: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    version: str | None = None
    updated_at: str | None = None
    scope: str | None = None
    text: str = Field(..., min_length=1)
    html: str = Field(..., min_length=1)

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, value: str) -> str:
        if "/" in value or "\\" in value:
            raise ValueError("filename must be a file name, not a path")
        if not value.endswith(".html"):
            raise ValueError("SOP document must be an .html file")
        return value

    model_config = ConfigDict(extra="forbid")


class Section(BaseModel):
    heading_path: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)

    model_config = ConfigDict(extra="forbid")


class Chunk(BaseModel):
    chunk_id: str = Field(..., min_length=1)
    doc_id: str = Field(..., min_length=1)
    filename: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    heading_path: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    embedding_text: str = Field(..., min_length=1)

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, value: str) -> str:
        if "/" in value or "\\" in value:
            raise ValueError("filename must be a file name, not a path")
        if not value.endswith(".html"):
            raise ValueError("chunk filename must be an .html file")
        return value

    @model_validator(mode="after")
    def validate_embedding_text(self):
        if self.title not in self.embedding_text:
            raise ValueError("embedding_text must include title")
        if self.heading_path not in self.embedding_text:
            raise ValueError("embedding_text must include heading_path")
        return self

    model_config = ConfigDict(extra="forbid")


class DocumentCreateRequest(BaseModel):
    id: str = Field(..., min_length=1)
    html: str = Field(..., min_length=1)

    model_config = ConfigDict(extra="forbid")


class DocumentCreateResponse(BaseModel):
    id: str
    title: str

    model_config = ConfigDict(extra="forbid")


class SearchResult(BaseModel):
    id: str
    filename: str
    title: str
    snippet: str
    score: float

    model_config = ConfigDict(extra="forbid")


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]

    model_config = ConfigDict(extra="forbid")


class ChunkSearchResult(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    title: str
    heading_path: str
    snippet: str
    score: float

    model_config = ConfigDict(extra="forbid")


class ChunkSearchResponse(BaseModel):
    query: str
    results: list[ChunkSearchResult]

    model_config = ConfigDict(extra="forbid")


class BM25ChunkResult(Chunk):
    bm25_score: float = Field(..., ge=0)


class VectorChunkResult(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    title: str
    heading_path: str
    text: str
    vector_score: float

    model_config = ConfigDict(extra="forbid")


class FusedChunkResult(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    title: str
    heading_path: str
    text: str
    rrf_score: float = Field(..., ge=0)
    rank_bm25: int | None = None
    rank_vector: int | None = None
    from_bm25: bool = False
    from_vector: bool = False
    bm25_score: float | None = None
    vector_score: float | None = None

    model_config = ConfigDict(extra="forbid")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    conversation_id: str | None = None

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("message cannot be empty")
        return value

    model_config = ConfigDict(extra="forbid")


class ReadFileArgs(BaseModel):
    fname: str = Field(..., min_length=1)

    @field_validator("fname")
    @classmethod
    def validate_fname(cls, value: str) -> str:
        if "/" in value or "\\" in value:
            raise ValueError("fname must be a file name, not a path")
        if "*" in value or "?" in value:
            raise ValueError("fname cannot include wildcards")
        if not value.endswith(".html") and value != "sop-index.json":
            raise ValueError("fname can only read .html SOP files or sop-index.json")
        return value

    model_config = ConfigDict(extra="forbid")


AgentEventType = Literal[
    "agent_start",
    "status",
    "tool_call",
    "tool_result",
    "answer_delta",
    "answer_done",
    "error",
    "done",
]


class AgentEvent(BaseModel):
    type: AgentEventType
    run_id: str = Field(..., min_length=1)
    step_id: str | None = None
    message: str | None = None
    tool: str | None = None
    args: dict | None = None
    result: str | None = None
    content: str | None = None
    error: str | None = None
    created_at: float = Field(default_factory=time.time)

    @model_validator(mode="after")
    def validate_by_type(self):
        if self.type == "tool_call":
            if self.tool != "readFile":
                raise ValueError("tool_call only allows readFile")
            if not self.args:
                raise ValueError("tool_call requires args")
        if self.type == "answer_delta" and self.content is None:
            raise ValueError("answer_delta requires content")
        if self.type == "error" and self.error is None:
            raise ValueError("error event requires error")
        return self

    model_config = ConfigDict(extra="forbid")
