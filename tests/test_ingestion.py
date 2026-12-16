import pymupdf
import pytest

from studybuddy.config import Settings
from studybuddy.core.db import AppDatabase
from studybuddy.core.ingestion import extract_plain_pdf_pages, ingest_bytes


def _make_pdf_bytes(page_texts: list[str]) -> bytes:
    """Create a minimal in-memory PDF where each entry is one page's text."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class _FakeLLM:
    def __init__(self, vision_reply: str = "# Scanned Page\n\nRecovered equation: $E = mc^2$") -> None:
        self.calls: list[tuple[bytes, str]] = []
        self.vision_reply = vision_reply

    def extract_image_markdown(self, image_bytes: bytes, mime_type: str = "image/png") -> str:
        self.calls.append((image_bytes, mime_type))
        return self.vision_reply


def test_digital_pdf_skips_vision_when_text_dense(tmp_path):
    db = AppDatabase(tmp_path / "test.db")
    llm = _FakeLLM()
    settings = Settings(_env_file=None, vision_min_chars_per_page=80)

    dense_text = (
        "# Scaled Dot-Product Attention\n\n"
        "We compute the matrix of outputs as softmax(QK^T / sqrt(d_k))V. " * 3
    )
    pdf_bytes = _make_pdf_bytes([dense_text])

    result = ingest_bytes(
        pdf_bytes,
        filename="attention.pdf",
        collection="ml_papers",
        db=db,
        llm=llm,
        settings=settings,
    )

    assert result.vision_pages_used == 0
    assert len(llm.calls) == 0
    assert len(result.chunks) >= 1
    assert all(c.metadata.page_number == 1 for c in result.chunks)
    assert all(c.metadata.is_vision_extracted is False for c in result.chunks)

    plain_pages = extract_plain_pdf_pages(pdf_bytes)
    assert len(plain_pages) == 1
    assert plain_pages[0][0] == 1
    assert "softmax" in plain_pages[0][1]


def test_scanned_page_triggers_vision_and_uses_sqlite_cache(tmp_path):
    db = AppDatabase(tmp_path / "test.db")
    llm = _FakeLLM()
    settings = Settings(_env_file=None, vision_min_chars_per_page=80)

    # Blank/scanned page (< 80 chars of native text)
    pdf_bytes = _make_pdf_bytes([""])

    first = ingest_bytes(
        pdf_bytes,
        filename="scanned.pdf",
        collection="ml_papers",
        db=db,
        llm=llm,
        settings=settings,
    )
    assert first.vision_pages_used == 1
    assert len(llm.calls) == 1
    assert any(c.metadata.is_vision_extracted for c in first.chunks)

    # Second ingest of the exact same PDF hits SQLite vision_cache with 0 new LLM calls
    second = ingest_bytes(
        pdf_bytes,
        filename="scanned.pdf",
        collection="ml_papers",
        db=db,
        llm=llm,
        settings=settings,
    )
    assert second.cache_hits == 1
    assert len(llm.calls) == 1
    assert any("Recovered equation" in c.text for c in second.chunks)


def test_corrupt_or_empty_pdf_raises_value_error(tmp_path):
    db = AppDatabase(tmp_path / "test.db")
    llm = _FakeLLM()

    with pytest.raises(ValueError):
        ingest_bytes(b"", filename="empty.pdf", collection="ml_papers", db=db, llm=llm)

    with pytest.raises(ValueError):
        ingest_bytes(b"not a pdf", filename="bad.pdf", collection="ml_papers", db=db, llm=llm)

    with pytest.raises(ValueError):
        extract_plain_pdf_pages(b"not a pdf")

    # Multi-page scanned PDF must respect max_vision_pages_per_doc cap
    settings = Settings(_env_file=None, vision_min_chars_per_page=80, max_vision_pages_per_doc=2)
    five_blank_pages = _make_pdf_bytes(["", "", "", "", ""])
    result = ingest_bytes(
        five_blank_pages,
        filename="many_scans.pdf",
        collection="ml_papers",
        db=db,
        llm=llm,
        settings=settings,
    )
    assert result.vision_pages_used == 2
    assert len(llm.calls) == 2


def test_png_upload_routes_to_vision(tmp_path):
    db = AppDatabase(tmp_path / "test.db")
    llm = _FakeLLM(vision_reply="# Architecture Diagram\n\nRetriever feeds FlashRank reranker.")
    settings = Settings(_env_file=None)

    result = ingest_bytes(
        b"\x89PNG\r\n\x1a\nfake_png_payload",
        filename="diagram.png",
        collection="session",
        source_scope="session",
        session_id="sess-1",
        db=db,
        llm=llm,
        settings=settings,
    )

    assert result.vision_pages_used == 1
    assert len(llm.calls) == 1
    assert llm.calls[0][1] == "image/png"
    assert len(result.chunks) == 1
    assert result.chunks[0].metadata.source_scope == "session"
    assert result.chunks[0].metadata.session_id == "sess-1"
    assert result.chunks[0].metadata.is_vision_extracted is True


def test_markdown_upload_ingests_cleanly(tmp_path):
    db = AppDatabase(tmp_path / "test.db")
    md_bytes = b"# FastAPI Streaming\n\nUse `StreamingResponse` for SSE endpoints."

    result = ingest_bytes(
        md_bytes,
        filename="fastapi_notes.md",
        collection="tech_docs",
        db=db,
    )

    assert result.vision_pages_used == 0
    assert result.document.chunk_count == len(result.chunks)
    assert result.chunks[0].metadata.page_number is None
    assert result.chunks[0].metadata.section_path == "FastAPI Streaming"
