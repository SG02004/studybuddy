# StudyBuddy

A transparent, evaluation-driven RAG copilot for technical documentation, research papers, and uploaded study notes.

## Planned Architecture
- **Two-tier ingestion:** Fast Markdown extraction (`pymupdf4llm`) with selective multimodal Vision fallback (`gemini-3.8-flash`) for scanned pages, figures, and image uploads.
- **Hybrid retrieval & reranking:** Local `Qdrant` dense embeddings (`BAAI/bge-small-en-v1.5`) + technical `BM25` combined via Reciprocal Rank Fusion (`RRF`) and reranked with `FlashRank`.
- **Grounded generation:** Explicit query rewriting, confidence-gated refusal, and verified `[source, p. X]` citations with per-stage latency tracing.
- **Service & UI:** `FastAPI` REST/SSE backend paired with a `Streamlit` workspace and offline ablation benchmark suite.

## Setup (Python 3.13)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
pytest
```
