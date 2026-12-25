"""All settings come from environment variables (.env), never from hardcoded secrets."""
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    collection: str = os.getenv("QDRANT_COLLECTION", "brand_docs")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "500"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "100"))
    top_k: int = int(os.getenv("TOP_K", "5"))
    # repr=False: printing Settings must never show the key.
    gemini_api_key: str = field(default=os.getenv("GEMINI_API_KEY", ""), repr=False)
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
    api_url: str = os.getenv("API_URL", "http://127.0.0.1:8001")      # where app.py finds api.py
    docs_dir: Path = PROJECT_ROOT / "data" / "docs"
    questions_file: Path = PROJECT_ROOT / "data" / "eval_questions.json"
    # Model files (~70 MB) are cached outside the OneDrive-synced project folder.
    model_cache_dir: Path = Path(
        os.getenv("FASTEMBED_CACHE_DIR", str(Path.home() / ".cache" / "fastembed"))
    )
