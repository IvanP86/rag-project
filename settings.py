"""Application configuration loaded from environment variables."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

NO_ANSWER = "В документах нет ответа"

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://host.docker.internal:11434/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "")
EMBED_MODEL = os.getenv("EMBED_MODEL", "")
DOCS_DIR = Path(os.getenv("DOCS_DIR", "/app/docs"))
LOG_DIR = Path(os.getenv("LOG_DIR", "/app/logs"))
CHROMA_PERSIST_DIR = Path(os.getenv("CHROMA_PERSIST_DIR", "/app/chroma"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "384"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "64"))
TOP_K = int(os.getenv("TOP_K", "5"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "512"))
MAX_QUERY_TOKENS = int(os.getenv("MAX_QUERY_TOKENS", "8000"))
QUERY_OVERLAP = int(os.getenv("QUERY_OVERLAP", "128"))
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "32"))
REQUEST_TIMEOUT_SECONDS = int(os.getenv("REQUEST_TIMEOUT_SECONDS", "295"))
INDEX_TIMEOUT_SECONDS = int(os.getenv("INDEX_TIMEOUT_SECONDS", "600"))
SEARCH_MODE = os.getenv("SEARCH_MODE", "simple").strip().lower()
SEARCH_CANDIDATES = int(os.getenv("SEARCH_CANDIDATES", "20"))
RRF_K = int(os.getenv("RRF_K", "60"))

SUPPORTED_EXTENSIONS = {".md", ".txt", ".csv", ".json", ".yaml", ".yml"}


def validate_settings() -> None:
    """Fail startup with a clear message when required configuration is absent."""
    missing = [
        name
        for name, value in (("LLM_MODEL", LLM_MODEL), ("EMBED_MODEL", EMBED_MODEL))
        if not value.strip()
    ]
    if missing:
        raise ValueError(f"Заполните обязательные переменные окружения: {', '.join(missing)}")
    if SEARCH_MODE not in {"simple", "hybrid"}:
        raise ValueError("SEARCH_MODE должен быть simple или hybrid")
    if CHUNK_SIZE <= 0 or CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError("CHUNK_SIZE должен быть больше CHUNK_OVERLAP, а CHUNK_OVERLAP неотрицателен")
    if (
        TOP_K <= 0
        or SEARCH_CANDIDATES <= 0
        or RRF_K <= 0
        or MAX_TOKENS <= 0
        or MAX_QUERY_TOKENS <= 0
        or QUERY_OVERLAP < 0
        or QUERY_OVERLAP >= MAX_QUERY_TOKENS
        or EMBED_BATCH_SIZE <= 0
        or REQUEST_TIMEOUT_SECONDS <= 0
        or REQUEST_TIMEOUT_SECONDS > 300
        or INDEX_TIMEOUT_SECONDS <= 0
    ):
        raise ValueError("Параметры поиска, размеры пакетов и таймауты заданы некорректно")
