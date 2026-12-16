"""Typed application settings loaded from environment variables and `.env`."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for StudyBuddy v2 models, storage, and retrieval."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # External LLM & Vision API keys (loaded from environment / .env)
    groq_api_key: str | None = None
    gemini_api_key: str | None = None

    # LLM and Vision model identifiers
    groq_default_model: str = "llama-3.1-8b-instant"
    groq_heavy_model: str = "llama-3.3-70b-versatile"
    gemini_model: str = "gemini-3.8-flash"

    # Local CPU ONNX embedding and cross-encoder reranker models
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    baseline_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "ms-marco-MiniLM-L-12-v2"

    # Local zero-infra storage paths and Qdrant collection names
    data_dir: Path = Path("data")
    db_path: Path = Path("data/app.db")
    qdrant_path: Path = Path("data/qdrant_db")
    qdrant_collection: str = "techdoc_bge"
    qdrant_baseline_collection: str = "techdoc_minilm_baseline"

    # Two-tier ingestion and structure-aware chunking parameters
    vision_min_chars_per_page: int = 80
    max_vision_pages_per_doc: int = 8
    chunk_max_chars: int = 1800
    chunk_overlap_chars: int = 250

    # Hybrid retrieval, Reciprocal Rank Fusion, and refusal gate thresholds
    dense_top_k: int = 15
    bm25_top_k: int = 15
    rrf_k: int = 60
    rerank_candidates: int = 15
    top_n: int = 5
    rerank_min_score: float = 0.20

    # FastAPI service URL consumed by the Streamlit UI
    api_base_url: str = "http://127.0.0.1:8000"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance so `.env` is parsed once per process."""
    return Settings()
