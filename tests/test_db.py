from studybuddy.core.db import AppDatabase
from studybuddy.core.models import (
    ChatMessage,
    ChunkMetadata,
    DocumentChunk,
    DocumentRecord,
    QueryTrace,
    RetrievedChunk,
)


def _make_chunk(
    chunk_id: str,
    doc_id: str,
    collection: str = "ml_papers",
    source_scope: str = "persistent",
    session_id: str | None = None,
    page_number: int | None = 1,
    text: str = "Sample technical chunk.",
) -> DocumentChunk:
    return DocumentChunk(
        text=text,
        metadata=ChunkMetadata(
            chunk_id=chunk_id,
            doc_id=doc_id,
            source_title=f"{doc_id}.pdf",
            collection=collection,
            source_scope=source_scope,
            session_id=session_id,
            page_number=page_number,
            section_path="1. Intro",
            is_vision_extracted=False,
            char_count=len(text),
        ),
    )


def test_upsert_get_and_delete_document(tmp_path):
    db = AppDatabase(tmp_path / "test.db")
    db.init_schema()

    doc1 = DocumentRecord(
        doc_id="doc-ml",
        source_title="attention.pdf",
        collection="ml_papers",
        source_scope="persistent",
        file_sha256="sha-1",
        chunk_count=2,
    )
    chunks1 = [
        _make_chunk("c1", "doc-ml", collection="ml_papers", text="Attention mechanism."),
        _make_chunk("c2", "doc-ml", collection="ml_papers", page_number=2, text="Multi-head."),
    ]
    doc2 = DocumentRecord(
        doc_id="doc-tech",
        source_title="fastapi.md",
        collection="tech_docs",
        source_scope="persistent",
        file_sha256="sha-2",
        chunk_count=1,
    )
    chunks2 = [_make_chunk("c3", "doc-tech", collection="tech_docs", text="FastAPI Depends.")]

    doc_sess = DocumentRecord(
        doc_id="doc-s1",
        source_title="notes.txt",
        collection="session",
        source_scope="session",
        session_id="sess-1",
        file_sha256="sha-3",
        chunk_count=1,
    )
    chunks_sess = [
        _make_chunk(
            "c4",
            "doc-s1",
            collection="session",
            source_scope="session",
            session_id="sess-1",
            text="Session upload content.",
        )
    ]

    db.upsert_document(doc1, chunks1)
    db.upsert_document(doc2, chunks2)
    db.upsert_document(doc_sess, chunks_sess)

    ml_chunks = db.get_chunks(scope="persistent", collections=["ml_papers"])
    assert [c.metadata.chunk_id for c in ml_chunks] == ["c1", "c2"]

    sess_chunks = db.get_chunks(scope="session", session_id="sess-1")
    assert [c.metadata.chunk_id for c in sess_chunks] == ["c4"]

    combined = db.get_chunks(scope="combined", collections=["tech_docs"], session_id="sess-1")
    assert {c.metadata.chunk_id for c in combined} == {"c3", "c4"}

    assert len(db.list_documents()) == 3
    collections = db.list_collections()
    assert {c["collection"] for c in collections} == {"ml_papers", "tech_docs"}

    assert db.delete_document("doc-ml") is True
    assert db.delete_document("missing-doc") is False
    assert db.get_chunks(scope="persistent", collections=["ml_papers"]) == []


def test_vision_cache_roundtrip(tmp_path):
    db = AppDatabase(tmp_path / "test.db")
    db.init_schema()

    assert db.get_vision_cache("deadbeef", 1) is None

    db.set_vision_cache("deadbeef", 1, "# Diagram\nEncoder -> Decoder")
    assert db.get_vision_cache("deadbeef", 1) == "# Diagram\nEncoder -> Decoder"

    # Updating same (sha256, page_num) overwrites cleanly
    db.set_vision_cache("deadbeef", 1, "# Updated Diagram")
    assert db.get_vision_cache("deadbeef", 1) == "# Updated Diagram"


def test_messages_and_session_deletion(tmp_path):
    db = AppDatabase(tmp_path / "test.db")
    db.init_schema()

    for idx in range(5):
        role = "user" if idx % 2 == 0 else "assistant"
        db.add_message(ChatMessage(session_id="s1", role=role, content=f"msg-{idx}"))

    all_msgs = db.get_messages("s1")
    assert [m.content for m in all_msgs] == ["msg-0", "msg-1", "msg-2", "msg-3", "msg-4"]

    recent_msgs = db.get_messages("s1", limit=2)
    assert [m.content for m in recent_msgs] == ["msg-3", "msg-4"]

    # Attach a session upload and verify delete_session removes both uploads and chat messages
    sess_doc = DocumentRecord(
        doc_id="doc-s1",
        source_title="upload.md",
        collection="session",
        source_scope="session",
        session_id="s1",
        file_sha256="sha-s1",
        chunk_count=1,
    )
    db.upsert_document(
        sess_doc,
        [_make_chunk("cs1", "doc-s1", collection="session", source_scope="session", session_id="s1")],
    )

    db.delete_session("s1")
    assert db.get_messages("s1") == []
    assert db.get_chunks(scope="session", session_id="s1") == []
    assert db.list_documents(session_id="s1") == []


def test_query_trace_roundtrip(tmp_path):
    db = AppDatabase(tmp_path / "test.db")
    db.init_schema()

    chunk = _make_chunk("c1", "doc-1", text="RRF combines dense and sparse ranks.")
    trace = QueryTrace(
        trace_id="t-1",
        session_id="s1",
        raw_query="How does RRF work?",
        standalone_query="How does Reciprocal Rank Fusion work?",
        retrieval_mode="hybrid_rrf_rerank",
        scope="persistent",
        collections=["ml_papers"],
        model_name="llama-3.1-8b-instant",
        refused=False,
        top_rerank_score=0.87,
        timings_ms={"dense": 12.5, "bm25": 3.1, "total": 90.0},
        retrieved_chunks=[RetrievedChunk(chunk=chunk, dense_rank=1, rrf_score=0.032, rerank_score=0.87)],
    )
    db.save_trace(trace)

    traces = db.list_traces(session_id="s1")
    assert len(traces) == 1
    assert traces[0] == trace
