"""Core Pydantic data schemas shared across ingestion, retrieval, and API layers."""

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class ChunkMetadata(BaseModel):
    """Provenance and scoping metadata stored with every indexed text chunk."""

    chunk_id: str
    doc_id: str
    source_title: str
    collection: str
    source_scope: Literal["persistent", "session"]
    session_id: str | None = None
    page_number: int | None = None
    section_path: str = ""
    is_vision_extracted: bool = False
    char_count: int = 0


class DocumentChunk(BaseModel):
    """A single chunk of document text paired with its metadata."""

    text: str
    metadata: ChunkMetadata


class RetrievedChunk(BaseModel):
    """A retrieved chunk annotated with dense, BM25, RRF, and reranker scores."""

    chunk: DocumentChunk
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None


class Citation(BaseModel):
    """A verified inline citation linking an answer claim to a retrieved chunk."""

    citation_index: int
    chunk_id: str
    source_title: str
    collection: str
    page_number: int | None = None
    section_path: str = ""
    excerpt: str
    rerank_score: float | None = None


class QueryTrace(BaseModel):
    """Full per-query telemetry for debugging, UI inspection, and benchmarking."""

    trace_id: str
    session_id: str
    raw_query: str
    standalone_query: str
    retrieval_mode: str
    scope: str
    collections: list[str] = Field(default_factory=list)
    model_name: str
    refused: bool
    top_rerank_score: float | None = None
    timings_ms: dict[str, float] = Field(default_factory=dict)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)


class AnswerResponse(BaseModel):
    """Final grounded response returned by the RAG pipeline and FastAPI service."""

    answer: str
    refused: bool
    citations: list[Citation] = Field(default_factory=list)
    trace: QueryTrace


class DocumentRecord(BaseModel):
    """Summary record of an ingested document persisted in SQLite."""

    doc_id: str
    source_title: str
    collection: str
    source_scope: Literal["persistent", "session"]
    session_id: str | None = None
    file_sha256: str = ""
    chunk_count: int = 0
    vision_pages_used: int = 0
    created_at: str = Field(default_factory=_utc_now_iso)


class ChatMessage(BaseModel):
    """A single conversational turn stored per session."""

    session_id: str
    role: Literal["user", "assistant", "system"]
    content: str
    created_at: str = Field(default_factory=_utc_now_iso)
