"""FastAPI entry point for the simple vector-search RAG application."""

import html
import json
import logging
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

from fastapi import Body, FastAPI, Query, Request
from openai import APITimeoutError, OpenAIError
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse

import settings
from rag_service import RagService, SYSTEM_PROMPT

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
LOGGER = logging.getLogger(__name__)
_history_lock = threading.Lock()
PAGE_PATH = Path(__file__).resolve().parent / "static" / "index.html"


def _record_request(
    question: str,
    queries: list[str],
    found: list[dict[str, object]],
    answer: str,
    prompts: list[str],
) -> None:
    """Append the required JSONL record and a readable prompt/answer history entry."""
    settings.LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_entry = {
        "question": question,
        "queries": queries,
        "found": [
            {"file": item["file"], "text": item["text"], "score": item["score"]}
            for item in found
        ],
        "answer": answer,
    }
    history_path = settings.LOG_DIR.parent / "HISTORY.md"
    timestamp = datetime.now(timezone.utc).isoformat()
    history_entry = (
        f"\n<details>\n<summary>{html.escape(timestamp)}</summary>\n\n"
        f"**Системный промпт**\n\n<pre>{html.escape(SYSTEM_PROMPT)}</pre>\n\n"
        + "".join(
            f"**Пользовательский промпт {index}**\n\n"
            f"<pre>{html.escape(prompt)}</pre>\n\n"
            for index, prompt in enumerate(prompts, start=1)
        )
        + f"**Ответ модели**\n\n<pre>{html.escape(answer)}</pre>\n\n</details>\n"
    )
    with _history_lock:
        with (settings.LOG_DIR / "queries.jsonl").open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
        with history_path.open("a", encoding="utf-8") as history_file:
            history_file.write(history_entry)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.validate_settings()
    service = RagService()
    service.index_documents()
    app.state.rag_service = service
    yield


app = FastAPI(title="Simple RAG", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """Serve the browser interface."""
    return FileResponse(PAGE_PATH, media_type="text/html; charset=utf-8")


@app.get("/health", response_class=PlainTextResponse)
def health() -> str:
    """Expose a basic liveness endpoint."""
    return "ok"


@app.get("/capabilities")
def capabilities(request: Request) -> JSONResponse:
    """Report search modes available to the browser UI."""
    service: RagService = request.app.state.rag_service
    return JSONResponse(
        {
            "default_search_mode": settings.SEARCH_MODE,
            "reranker_available": service.reranker_available,
        }
    )


@app.post("/ask", response_class=PlainTextResponse)
def ask(
    request: Request,
    question: Annotated[str, Body(media_type="text/plain")],
    search_mode: str = Query(default=settings.SEARCH_MODE),
) -> PlainTextResponse:
    """Return a Russian answer grounded in the indexed documents."""
    if not question.strip():
        return PlainTextResponse("Вопрос не должен быть пустым", status_code=400)
    if search_mode not in settings.SEARCH_MODES:
        return PlainTextResponse("Неизвестный режим поиска", status_code=400)
    service: RagService = request.app.state.rag_service
    if search_mode == "hybrid_rerank" and not service.reranker_available:
        return PlainTextResponse(
            "Реранкер недоступен: проверьте настройку и локальную модель",
            status_code=503,
        )
    try:
        answer, queries, found, prompts = service.answer(question, search_mode)
        _record_request(question, queries, found, answer, prompts)
        return PlainTextResponse(answer, media_type="text/plain; charset=utf-8")
    except (TimeoutError, APITimeoutError) as error:
        LOGGER.warning("Время обработки вопроса истекло")
        return PlainTextResponse(str(error), status_code=504)
    except (OpenAIError, OSError, ValueError) as error:
        LOGGER.exception("Не удалось обработать вопрос")
        return PlainTextResponse(
            "Ошибка поиска, обращения к Ollama или записи журналов",
            status_code=502,
        )
