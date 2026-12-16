import pytest

from studybuddy.core.chunking import fixed_char_chunker, section_aware_chunker


def test_tracks_markdown_heading_hierarchy():
    md = (
        "# 1. Intro\n"
        "General background.\n\n"
        "## 1.2 Attention\n"
        "Scaled dot-product attention scales by sqrt(d_k).\n"
    )
    chunks = section_aware_chunker(
        md,
        doc_id="doc-1",
        source_title="attention.md",
        collection="ml_papers",
        max_chars=1800,
    )

    assert len(chunks) >= 1
    attention_chunks = [c for c in chunks if "sqrt(d_k)" in c.text]
    assert len(attention_chunks) == 1
    assert attention_chunks[0].metadata.section_path == "1. Intro > 1.2 Attention"
    assert attention_chunks[0].metadata.char_count == len(attention_chunks[0].text)


def test_preserves_fenced_code_block_when_under_limit():
    code_block = "```python\ndef rrf_score(rank: int, k: int = 60) -> float:\n    return 1.0 / (k + rank)\n```"
    md = (
        "# Retrieval\n"
        + ("Intro prose. " * 20)
        + "\n\n"
        + code_block
        + "\n\n"
        + ("Trailing notes. " * 20)
    )
    chunks = section_aware_chunker(
        md,
        doc_id="doc-2",
        source_title="retrieval.md",
        collection="tech_docs",
        max_chars=450,
        overlap_chars=50,
    )

    matching = [c for c in chunks if "def rrf_score" in c.text]
    assert len(matching) == 1
    assert "return 1.0 / (k + rank)" in matching[0].text
    assert matching[0].text.count("```") == 2


def test_oversized_single_block_splits_safely():
    # Single 4,000+ char code block under a heading
    lines = [f"row_{i:03d} = value_{i:03d} * 2  # keep_token_{i:03d}" for i in range(95)]
    oversized_code = "```python\n" + "\n".join(lines) + "\n```"
    assert len(oversized_code) > 4000

    md = "# 2. Big Table\n\n" + oversized_code
    chunks = section_aware_chunker(
        md,
        doc_id="doc-3",
        source_title="big.md",
        collection="tech_docs",
        max_chars=1800,
        overlap_chars=250,
    )

    assert len(chunks) >= 3
    for chunk in chunks:
        assert len(chunk.text) <= 1800
        assert chunk.metadata.section_path == "2. Big Table"

    # Verify zero lines/characters were dropped from the 4,000+ char block
    combined = "\n".join(c.text for c in chunks)
    for i in range(95):
        assert f"keep_token_{i:03d}" in combined


def test_fixed_char_chunker_baseline():
    text = "".join(str(i % 10) for i in range(1500))
    chunks = fixed_char_chunker(
        text,
        doc_id="doc-base",
        source_title="raw.pdf",
        collection="ml_papers",
        page_number=2,
        chunk_size=800,
        chunk_overlap=300,
    )

    assert len(chunks) == 3
    assert chunks[0].text == text[0:800]
    assert chunks[1].text == text[500:1300]
    assert chunks[2].text == text[1000:1500]
    assert all(c.metadata.page_number == 2 for c in chunks)
    assert len({c.metadata.chunk_id for c in chunks}) == 3


def test_fixed_char_chunker_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        fixed_char_chunker(
            "hello world",
            doc_id="d1",
            source_title="t.txt",
            collection="c",
            chunk_size=100,
            chunk_overlap=100,
        )
