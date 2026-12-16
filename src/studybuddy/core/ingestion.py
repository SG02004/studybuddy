"""Two-tier multimodal ingestion for Markdown, text, images, and PDFs."""

import hashlib
from pathlib import Path
from typing import Literal

import pymupdf
import pymupdf4llm
from pydantic import BaseModel

from studybuddy.config import Settings, get_settings
from studybuddy.core.chunking import section_aware_chunker
from studybuddy.core.db import AppDatabase
from studybuddy.core.llm import LLMClient
from studybuddy.core.models import DocumentChunk, DocumentRecord

_IMAGE_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


class IngestionResult(BaseModel):
    """Result returned after ingesting a document into chunks and persistence."""

    document: DocumentRecord
    chunks: list[DocumentChunk]
    vision_pages_used: int = 0
    cache_hits: int = 0


def _open_pdf(content: bytes, filename: str) -> pymupdf.Document:
    """Open PDF bytes safely, raising ValueError on empty or malformed files."""
    if not content:
        raise ValueError(f"PDF file '{filename}' is empty.")
    try:
        doc = pymupdf.open(stream=content, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Invalid or corrupt PDF file '{filename}': {exc}") from exc

    if len(doc) == 0:
        doc.close()
        raise ValueError(f"PDF file '{filename}' contains zero pages.")
    return doc


def extract_plain_pdf_pages(content: bytes) -> list[tuple[int, str]]:
    """Extract raw plain-text PDF pages (1-indexed) for the v1 baseline evaluation."""
    doc = _open_pdf(content, "<memory.pdf>")
    try:
        return [(idx + 1, doc[idx].get_text("text")) for idx in range(len(doc))]
    finally:
        doc.close()


def _resolve_vision_markdown(
    *,
    image_bytes: bytes,
    mime_type: str,
    file_sha256: str,
    page_num: int,
    db: AppDatabase | None,
    llm: LLMClient | None,
    can_call_vision: bool,
) -> tuple[str | None, bool, bool]:
    """Return `(markdown_text, used_live_vision, hit_cache)` for a page or image."""
    if db is not None:
        cached = db.get_vision_cache(file_sha256, page_num)
        if cached is not None:
            return cached, False, True

    if not can_call_vision or llm is None:
        return None, False, False

    markdown = llm.extract_image_markdown(image_bytes, mime_type=mime_type)
    if db is not None and markdown:
        db.set_vision_cache(file_sha256, page_num, markdown)
    return markdown, True, False


def ingest_bytes(
    content: bytes,
    filename: str,
    collection: str = "default",
    source_scope: Literal["persistent", "session"] = "persistent",
    session_id: str | None = None,
    doc_id: str | None = None,
    db: AppDatabase | None = None,
    llm: LLMClient | None = None,
    settings: Settings | None = None,
) -> IngestionResult:
    """Ingest raw file bytes (`.md`, `.txt`, `.png`, `.jpg`, `.jpeg`, `.pdf`) into chunks."""
    if not content:
        raise ValueError(f"Uploaded file '{filename}' is empty.")

    cfg = settings or get_settings()
    file_sha256 = hashlib.sha256(content).hexdigest()
    resolved_doc_id = doc_id or f"doc-{file_sha256[:16]}"
    ext = Path(filename).suffix.lower()

    chunks: list[DocumentChunk] = []
    vision_pages_used = 0
    cache_hits = 0

    if ext in {".md", ".txt"}:
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"File '{filename}' must be valid UTF-8 text.") from exc
        if not text.strip():
            raise ValueError(f"File '{filename}' contains no readable text.")
        chunks = section_aware_chunker(
            text,
            doc_id=resolved_doc_id,
            source_title=filename,
            collection=collection,
            source_scope=source_scope,
            session_id=session_id,
            page_number=None,
            is_vision_extracted=False,
            max_chars=cfg.chunk_max_chars,
            overlap_chars=cfg.chunk_overlap_chars,
        )

    elif ext in _IMAGE_MIME_TYPES:
        active_llm = llm or LLMClient(cfg)
        md_text, used_live, hit_cache = _resolve_vision_markdown(
            image_bytes=content,
            mime_type=_IMAGE_MIME_TYPES[ext],
            file_sha256=file_sha256,
            page_num=1,
            db=db,
            llm=active_llm,
            can_call_vision=cfg.max_vision_pages_per_doc > 0,
        )
        if used_live:
            vision_pages_used += 1
        if hit_cache:
            cache_hits += 1
        if md_text:
            chunks = section_aware_chunker(
                md_text,
                doc_id=resolved_doc_id,
                source_title=filename,
                collection=collection,
                source_scope=source_scope,
                session_id=session_id,
                page_number=1,
                is_vision_extracted=True,
                max_chars=cfg.chunk_max_chars,
                overlap_chars=cfg.chunk_overlap_chars,
            )

    elif ext == ".pdf":
        pdf_doc = _open_pdf(content, filename)
        try:
            for page_idx in range(len(pdf_doc)):
                page_num = page_idx + 1
                page = pdf_doc[page_idx]
                plain_text = page.get_text("text").strip()
                native_md = pymupdf4llm.to_markdown(
                    pdf_doc, pages=[page_idx], show_progress=False
                ).strip()

                low_text = len(plain_text) < cfg.vision_min_chars_per_page
                has_figures = len(page.get_images()) > 0
                is_vision = False
                page_text = native_md or plain_text

                if low_text or has_figures:
                    can_call = vision_pages_used < cfg.max_vision_pages_per_doc
                    img_bytes = b""
                    if can_call and (db is None or db.get_vision_cache(file_sha256, page_num) is None):
                        img_bytes = page.get_pixmap(dpi=150).tobytes("png")

                    try:
                        vision_md, used_live, hit_cache = _resolve_vision_markdown(
                            image_bytes=img_bytes,
                            mime_type="image/png",
                            file_sha256=file_sha256,
                            page_num=page_num,
                            db=db,
                            llm=llm,
                            can_call_vision=can_call,
                        )
                    except RuntimeError:
                        # If Vision is unconfigured on a text-dense page with figures, keep native text.
                        if not low_text:
                            vision_md, used_live, hit_cache = None, False, False
                        else:
                            raise

                    if used_live:
                        vision_pages_used += 1
                    if hit_cache:
                        cache_hits += 1
                    if vision_md:
                        is_vision = True
                        page_text = (
                            vision_md
                            if low_text
                            else f"{page_text}\n\n{vision_md}".strip()
                        )

                if page_text.strip():
                    page_chunks = section_aware_chunker(
                        page_text,
                        doc_id=resolved_doc_id,
                        source_title=filename,
                        collection=collection,
                        source_scope=source_scope,
                        session_id=session_id,
                        page_number=page_num,
                        is_vision_extracted=is_vision,
                        max_chars=cfg.chunk_max_chars,
                        overlap_chars=cfg.chunk_overlap_chars,
                        start_index=len(chunks),
                    )
                    chunks.extend(page_chunks)
        finally:
            pdf_doc.close()

    else:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported types: .pdf, .md, .txt, .png, .jpg, .jpeg"
        )

    doc_record = DocumentRecord(
        doc_id=resolved_doc_id,
        source_title=filename,
        collection=collection,
        source_scope=source_scope,
        session_id=session_id,
        file_sha256=file_sha256,
        chunk_count=len(chunks),
        vision_pages_used=vision_pages_used,
    )
    if db is not None:
        db.upsert_document(doc_record, chunks)

    return IngestionResult(
        document=doc_record,
        chunks=chunks,
        vision_pages_used=vision_pages_used,
        cache_hits=cache_hits,
    )
