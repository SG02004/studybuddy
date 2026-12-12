import json

import pytest
from pydantic import ValidationError

from studybuddy.config import Settings, get_settings
from studybuddy.core.models import (
    AnswerResponse,
    ChatMessage,
    ChunkMetadata,
    Citation,
    DocumentChunk,
    DocumentRecord,
    QueryTrace,
    RetrievedChunk,
)


def test_settings_defaults():
    settings = Settings(_env_file=None)

    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.reranker_model == "ms-marco-MiniLM-L-12-v2"
    assert settings.rrf_k == 60
    assert settings.rerank_min_score == 0.20
    assert settings.gemini_model == "gemini-3.8-flash"
    assert isinstance(get_settings(), Settings)


def test_chunk_metadata_rejects_invalid_source_scope():
    with pytest.raises(ValidationError):
        ChunkMetadata(
            chunk_id="c1",
            doc_id="d1",
            source_title="paper.pdf",
            collection="ml_papers",
            source_scope="bad",
            char_count=42,
        )


def test_answer_response_json_roundtrip():
    metadata = ChunkMetadata(
        chunk_id="chunk-001",
        doc_id="doc-001",
        source_title="attention.pdf",
        collection="ml_papers",
        source_scope="persistent",
        page_number=3,
        section_path="3. Architecture > 3.2 Attention",
        is_vision_extracted=False,
        char_count=128,
    )
    chunk = DocumentChunk(text="Scaled dot-product attention divides by sqrt(d_k).", metadata=metadata)
    retrieved = RetrievedChunk(
        chunk=chunk,
        dense_rank=1,
        dense_score=0.88,
        bm25_rank=2,
        bm25_score=4.5,
        rrf_score=0.032,
        rerank_score=0.91,
    )
    citation = Citation(
        citation_index=1,
        chunk_id="chunk-001",
        source_title="attention.pdf",
        collection="ml_papers",
        page_number=3,
        section_path="3. Architecture > 3.2 Attention",
        excerpt="Scaled dot-product attention divides by sqrt(d_k).",
        rerank_score=0.91,
    )
    trace = QueryTrace(
        trace_id="trace-1",
        session_id="sess-1",
        raw_query="Why scale attention?",
        standalone_query="Why does scaled dot-product attention scale by sqrt(d_k)?",
        retrieval_mode="hybrid_rrf_rerank",
        scope="persistent",
        collections=["ml_papers"],
        model_name="llama-3.1-8b-instant",
        refused=False,
        top_rerank_score=0.91,
        timings_ms={"rewrite": 12.0, "dense": 15.0, "bm25": 3.0, "rerank": 25.0, "total": 120.0},
        retrieved_chunks=[retrieved],
    )
    response = AnswerResponse(
        answer="It divides by sqrt(d_k) to prevent large dot products [1].",
        refused=False,
        citations=[citation],
        trace=trace,
    )

    raw_json = response.model_dump_json()
    parsed = json.loads(raw_json)
    assert parsed["citations"][0]["citation_index"] == 1
    assert parsed["trace"]["top_rerank_score"] == 0.91

    restored = AnswerResponse.model_validate_json(raw_json)
    assert restored == response


def test_document_record_and_chat_message_defaults():
    doc = DocumentRecord(
        doc_id="doc-1",
        source_title="fastapi_guide.md",
        collection="tech_docs",
        source_scope="persistent",
        file_sha256="abc123",
        chunk_count=5,
    )
    msg = ChatMessage(
        session_id="sess-1",
        role="user",
        content="How does SSE work in FastAPI?",
    )

    assert doc.vision_pages_used == 0
    assert doc.created_at
    assert msg.role == "user"
    assert msg.created_at
