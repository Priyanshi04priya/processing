"""Application settings loaded from environment variables / .env file."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central config — change values in .env, not in code."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str = ""
    openai_model: str = "gpt-4.1-mini"

    qdrant_host: str = "localhost"
    qdrant_port: int = 6333

    redis_url: str = "redis://localhost:6379/0"

    api_host: str = "0.0.0.0"
    api_port: int = 8000

    upload_dir: str = "uploads"

    chunk_size: int = 1000
    chunk_overlap: int = 200

    top_k: int = 5
    min_rerank_score: float = 0.3
    max_correction_loops: int = 2

    # Embedding model used for Qdrant vectors
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384

    # Cross-encoder for re-ranking
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"


settings = Settings()


def has_openai_key() -> bool:
    """True only when a real-looking OpenAI key is configured."""
    key = (settings.openai_api_key or "").strip()
    if not key:
        return False
    # Ignore .env.example placeholders
    if "your-key" in key.lower() or key.startswith("sk-your"):
        return False
    return True
