"""Structure-aware Markdown chunker and v1 baseline fixed-character splitter."""

import re
from typing import Literal

from studybuddy.core.models import ChunkMetadata, DocumentChunk

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def _fence_marker(line: str) -> str | None:
    stripped = line.lstrip()
    if stripped.startswith("```"):
        return "```"
    if stripped.startswith("~~~"):
        return "~~~"
    return None


def _parse_markdown_blocks(text: str) -> list[tuple[str, str]]:
    """Split Markdown into `(section_path, block_text)` pairs while keeping fences/tables intact."""
    lines = text.splitlines()
    blocks: list[tuple[str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    section_path = ""

    paragraph_lines: list[str] = []
    fence_lines: list[str] = []
    table_lines: list[str] = []
    active_fence: str | None = None

    def flush_paragraph() -> None:
        if paragraph_lines:
            joined = "\n".join(paragraph_lines).strip()
            if joined:
                blocks.append((section_path, joined))
            paragraph_lines.clear()

    def flush_table() -> None:
        if table_lines:
            joined = "\n".join(table_lines).strip()
            if joined:
                blocks.append((section_path, joined))
            table_lines.clear()

    for line in lines:
        marker = _fence_marker(line)

        if active_fence is not None:
            fence_lines.append(line)
            if marker == active_fence:
                blocks.append((section_path, "\n".join(fence_lines).strip()))
                fence_lines.clear()
                active_fence = None
            continue

        if marker is not None:
            flush_paragraph()
            flush_table()
            active_fence = marker
            fence_lines.append(line)
            continue

        heading_match = _HEADING_RE.match(line)
        if heading_match:
            flush_paragraph()
            flush_table()
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            section_path = " > ".join(item[1] for item in heading_stack)
            paragraph_lines.append(line)
            continue

        if line.lstrip().startswith("|"):
            flush_paragraph()
            table_lines.append(line)
            continue

        flush_table()
        if not line.strip():
            flush_paragraph()
        else:
            paragraph_lines.append(line)

    flush_paragraph()
    flush_table()
    if fence_lines:
        blocks.append((section_path, "\n".join(fence_lines).strip()))

    return blocks


def _split_oversized_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Slice a single oversized block into `<= max_chars` pieces without dropping text."""
    if len(text) <= max_chars:
        return [text]

    safe_overlap = max(0, min(overlap_chars, max_chars - 1))
    pieces: list[str] = []
    start = 0
    total_len = len(text)

    while start < total_len:
        end = min(start + max_chars, total_len)
        if end < total_len:
            # Prefer breaking on a newline or space in the second half of the window.
            search_from = start + max_chars // 2
            nl_pos = text.rfind("\n", search_from, end)
            ws_pos = text.rfind(" ", search_from, end)
            split_at = max(nl_pos, ws_pos)
            if split_at > start:
                end = split_at + 1

        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)

        if end >= total_len:
            break

        next_start = end - safe_overlap
        if next_start <= start:
            next_start = end
        start = next_start

    return pieces


def _tail_overlap(text: str, overlap_chars: int) -> str:
    """Extract a clean trailing overlap snippet aligned on a word/line boundary."""
    if overlap_chars <= 0 or len(text) <= overlap_chars:
        return text if overlap_chars > 0 else ""

    raw_tail = text[-overlap_chars:]
    break_pos = raw_tail.find("\n")
    if break_pos == -1:
        break_pos = raw_tail.find(" ")
    if 0 <= break_pos < len(raw_tail) - 1:
        return raw_tail[break_pos + 1 :].strip()
    return raw_tail.strip()


def _build_chunk(
    text: str,
    *,
    chunk_index: int,
    doc_id: str,
    source_title: str,
    collection: str,
    source_scope: Literal["persistent", "session"],
    session_id: str | None,
    page_number: int | None,
    section_path: str,
    is_vision_extracted: bool,
) -> DocumentChunk:
    page_tag = page_number if page_number is not None else 0
    return DocumentChunk(
        text=text,
        metadata=ChunkMetadata(
            chunk_id=f"{doc_id}:p{page_tag}:{chunk_index}",
            doc_id=doc_id,
            source_title=source_title,
            collection=collection,
            source_scope=source_scope,
            session_id=session_id,
            page_number=page_number,
            section_path=section_path,
            is_vision_extracted=is_vision_extracted,
            char_count=len(text),
        ),
    )


def section_aware_chunker(
    text: str,
    doc_id: str,
    source_title: str,
    collection: str,
    source_scope: Literal["persistent", "session"] = "persistent",
    session_id: str | None = None,
    page_number: int | None = None,
    is_vision_extracted: bool = False,
    max_chars: int = 1800,
    overlap_chars: int = 250,
    start_index: int = 0,
) -> list[DocumentChunk]:
    """Chunk Markdown by heading sections while keeping code fences and tables intact."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < max_chars")
    if not text or not text.strip():
        return []

    blocks = _parse_markdown_blocks(text)
    packed: list[tuple[str, str]] = []
    current_section = ""
    current_text = ""

    for sec_path, block in blocks:
        if len(block) > max_chars:
            if current_text:
                packed.append((current_section, current_text))
                current_text = ""
            for sub_piece in _split_oversized_text(block, max_chars, overlap_chars):
                packed.append((sec_path, sub_piece))
            current_section = sec_path
            continue

        if not current_text:
            current_section = sec_path
            current_text = block
            continue

        same_section = sec_path == current_section
        candidate = f"{current_text}\n\n{block}"
        if same_section and len(candidate) <= max_chars:
            current_text = candidate
            continue

        packed.append((current_section, current_text))
        if same_section and overlap_chars > 0:
            overlap = _tail_overlap(current_text, overlap_chars)
            with_overlap = f"{overlap}\n\n{block}" if overlap else block
            current_text = with_overlap if len(with_overlap) <= max_chars else block
        else:
            current_text = block
        current_section = sec_path

    if current_text:
        packed.append((current_section, current_text))

    return [
        _build_chunk(
            chunk_text,
            chunk_index=start_index + idx,
            doc_id=doc_id,
            source_title=source_title,
            collection=collection,
            source_scope=source_scope,
            session_id=session_id,
            page_number=page_number,
            section_path=sec_path,
            is_vision_extracted=is_vision_extracted,
        )
        for idx, (sec_path, chunk_text) in enumerate(packed)
    ]


def fixed_char_chunker(
    text: str,
    doc_id: str,
    source_title: str,
    collection: str,
    source_scope: Literal["persistent", "session"] = "persistent",
    session_id: str | None = None,
    page_number: int | None = None,
    is_vision_extracted: bool = False,
    chunk_size: int = 800,
    chunk_overlap: int = 300,
    start_index: int = 0,
) -> list[DocumentChunk]:
    """Fixed-size sliding character splitter reproducing the v1 baseline."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")
    if not text or not text.strip():
        return []

    step = chunk_size - chunk_overlap
    chunks: list[DocumentChunk] = []
    start = 0
    idx = 0

    while start < len(text):
        piece = text[start : start + chunk_size]
        if piece.strip():
            chunks.append(
                _build_chunk(
                    piece,
                    chunk_index=start_index + idx,
                    doc_id=doc_id,
                    source_title=source_title,
                    collection=collection,
                    source_scope=source_scope,
                    session_id=session_id,
                    page_number=page_number,
                    section_path="",
                    is_vision_extracted=is_vision_extracted,
                )
            )
            idx += 1
        if start + chunk_size >= len(text):
            break
        start += step

    return chunks
