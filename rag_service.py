"""Document indexing, vector retrieval, and answer generation."""

import csv
import hashlib
import io
import logging
import re
import time
from typing import Any

import chromadb
from nltk.stem.snowball import SnowballStemmer
from rank_bm25 import BM25Okapi
import tiktoken
from openai import OpenAI

import settings
from reranker import CrossEncoderReranker

LOGGER = logging.getLogger(__name__)
_TOKEN_PATTERN = re.compile(r"[а-яё]+|[a-z0-9]+")
_RUSSIAN_TOKEN_PATTERN = re.compile(r"[а-яё]+")
_RUSSIAN_STEMMER = SnowballStemmer("russian")
_MAX_ANSWER_QUESTION_TOKENS = 1024
SYSTEM_PROMPT = f"""Ты отвечаешь на вопросы только по переданному контексту документов.
Пиши по-русски. Не добавляй сведения, которых нет в контексте.
В таблицах сопоставляй значения с заголовками столбцов и используй строку «ИТОГО», если она есть.
Если в контексте есть сведения, необходимые для ответа, ответь прямо.
Для числового значения сохрани погрешность и единицу измерения, если они указаны.
Если источники содержат разные значения, используй значение, явно обозначенное
как актуальное или действующее. Значения, прямо помеченные как устаревшие или
исторические, не считай противоречием и не используй вместо актуального.
Для события укажи дату, место и участников или авторов, когда вопрос об этом
спрашивает или эти сведения нужны для различения событий.
Не отказывайся от ответа из-за отсутствия необязательных сопутствующих деталей.
Если контекст не содержит ответа, ответь ровно: «{settings.NO_ANSWER}».
Если ответ есть, в конце перечисли файлы-источники из контекста, не выдумывая имена файлов."""


class RagService:
    """Manage a persistent Chroma index and answer independent user questions."""

    def __init__(self) -> None:
        self.encoder = tiktoken.get_encoding("cl100k_base")
        self.bm25_index: BM25Okapi | None = None
        self.bm25_ids: list[str] = []
        self.bm25_documents: list[str] = []
        self.bm25_metadatas: list[dict[str, Any]] = []
        self.reranker: CrossEncoderReranker | None = (
            CrossEncoderReranker(
                settings.RERANKER_MODEL_PATH,
                settings.RERANKER_BATCH_SIZE,
                settings.RERANKER_MAX_LENGTH,
            )
            if settings.RERANKER_ENABLED
            else None
        )
        self.client = OpenAI(
            base_url=settings.LLM_BASE_URL.rstrip("/"),
            api_key="ollama",
            timeout=settings.INDEX_TIMEOUT_SECONDS,
            max_retries=0,
        )
        self.chroma = chromadb.PersistentClient(path=str(settings.CHROMA_PERSIST_DIR))
        self.collection = self.chroma.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"},
        )

    def index_documents(self) -> None:
        """Index changed supported documents and remove chunks for deleted files."""
        if not settings.DOCS_DIR.is_dir():
            raise FileNotFoundError(f"Каталог документов не найден: {settings.DOCS_DIR}")

        chunks: list[tuple[str, str, str, str]] = []
        for path in sorted(settings.DOCS_DIR.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in settings.SUPPORTED_EXTENSIONS:
                continue
            relative_path = path.relative_to(settings.DOCS_DIR).as_posix()
            text = path.read_text(encoding="utf-8-sig")
            if path.suffix.lower() == ".csv":
                lines = text.splitlines()
                header_index = next(
                    (
                        index
                        for index, line in enumerate(lines)
                        if line.strip() and not line.lstrip().startswith("#")
                    ),
                    None,
                )
                if header_index is not None:
                    header = lines[header_index]
                    body = "\n".join(lines[:header_index] + lines[header_index + 1 :])
                    file_chunks = self._chunk_text(body, prefix=header)
                else:
                    file_chunks = self._chunk_text(text)
            else:
                file_chunks = self._chunk_text(text)
            for number, content in enumerate(file_chunks, start=0):
                chunk_id = hashlib.sha256(f"{relative_path}:{number}".encode()).hexdigest()
                content_hash = hashlib.sha256(content.encode()).hexdigest()
                chunks.append((chunk_id, relative_path, content, content_hash))

        existing = self.collection.get(include=["metadatas"])
        existing_ids = set(existing["ids"])
        desired_ids = {chunk[0] for chunk in chunks}
        stale_ids = existing_ids - desired_ids
        if stale_ids:
            self.collection.delete(ids=list(stale_ids))

        existing_hashes = {
            chunk_id: metadata.get("content_hash")
            for chunk_id, metadata in zip(existing["ids"], existing["metadatas"] or [])
        }
        changed = [chunk for chunk in chunks if existing_hashes.get(chunk[0]) != chunk[3]]
        for offset in range(0, len(changed), settings.EMBED_BATCH_SIZE):
            batch = changed[offset : offset + settings.EMBED_BATCH_SIZE]
            embeddings = self._embed([chunk[2] for chunk in batch], settings.INDEX_TIMEOUT_SECONDS)
            self.collection.upsert(
                ids=[chunk[0] for chunk in batch],
                documents=[chunk[2] for chunk in batch],
                embeddings=embeddings,
                metadatas=[
                    {"file": chunk[1], "content_hash": chunk[3]} for chunk in batch
                ],
            )
        self._rebuild_bm25_index()
        LOGGER.info(
            "Индексация завершена: режим %s, документов с чанками %d, обновлено чанков %d, удалено %d",
            settings.SEARCH_MODE,
            len({chunk[1] for chunk in chunks}),
            len(changed),
            len(stale_ids),
        )

    def answer(
        self, question: str, search_mode: str | None = None
    ) -> tuple[str, list[str], list[dict[str, Any]], list[str]]:
        """Search each bounded query segment and generate a grounded answer."""
        selected_search_mode = search_mode or settings.SEARCH_MODE
        if selected_search_mode not in settings.SEARCH_MODES:
            raise ValueError(f"Неизвестный режим поиска: {selected_search_mode}")
        if selected_search_mode == "hybrid_rerank" and not self.reranker:
            raise ValueError("Реранкер не включён или его локальная модель недоступна")

        deadline = time.monotonic() + settings.REQUEST_TIMEOUT_SECONDS
        query_parts = self._split_query(question)
        answer_question = question
        search_queries = query_parts
        primary_limit = 0
        if len(query_parts) > 1:
            answer_question = self._focus_long_question(question)
            search_focus = self._search_focus_question(answer_question)
            search_queries = [search_focus, *query_parts]
            primary_limit = max(1, settings.TOP_K // 2)
        matches_by_part = [
            self._search(part, deadline, selected_search_mode)
            for part in search_queries
        ]
        found = self._merge_matches(matches_by_part, primary_limit=primary_limit)
        context = "\n\n".join(
            f"[Файл: {item['file']}]\n{item['text']}" for item in found
        )
        user_prompt = (
            f"Вопрос:\n{answer_question}\n\nКонтекст документов:\n{context}\n\n"
            "Ответь на вопрос только по этому контексту. Для таблиц используй заголовки "
            "столбцов, чтобы определить значение нужного поля."
        )
        prompts = [user_prompt]
        if not found:
            return settings.NO_ANSWER, search_queries, found, prompts
        response = self.client.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
            max_tokens=settings.MAX_TOKENS,
            extra_body={
                "think": False,
                "reasoning": {"effort": "none"},
            },
            timeout=self._remaining(deadline),
        )
        answer = (response.choices[0].message.content or "").strip()
        if not answer:
            raise ValueError("Модель вернула пустой ответ")
        if answer.startswith(settings.NO_ANSWER):
            answer = self._extract_csv_answer(answer_question, found)
            if not answer:
                return settings.NO_ANSWER, search_queries, found, prompts
        unique_sources = list(dict.fromkeys(item["file"] for item in found))
        answer = re.sub(
            r"\n*(?:источники|файлы-источники)\s*:\s*.*$",
            "",
            answer,
            flags=re.IGNORECASE | re.DOTALL,
        ).strip()
        answer += "\n\nИсточники:\n" + "\n".join(
            f"- {source}" for source in unique_sources
        )
        return answer, search_queries, found, prompts

    @staticmethod
    def _extract_csv_answer(
        question: str, found: list[dict[str, Any]]
    ) -> str | None:
        years = set(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", question))
        if not years:
            return None

        normalized_question = question.lower().replace("ё", "е").replace("_", " ")
        normalized_question = re.sub(r"[^а-яa-z0-9]+", " ", normalized_question)
        question_terms = set(RagService._tokenize_bm25(question))
        for item in found:
            if not item.get("file", "").lower().endswith(".csv"):
                continue
            lines = item.get("text", "").splitlines()
            header_index = next(
                (
                    index
                    for index, line in enumerate(lines)
                    if line.strip()
                    and not line.lstrip().startswith("#")
                    and "," in line
                ),
                None,
            )
            if header_index is None:
                continue

            headers = next(csv.reader([lines[header_index]]))
            year_index = next(
                (
                    index
                    for index, header in enumerate(headers)
                    if set(RagService._tokenize_bm25(header)) & {"год", "year"}
                ),
                None,
            )
            if year_index is None:
                continue

            rows = [
                row
                for row in csv.reader(lines[header_index + 1 :])
                if len(row) == len(headers) and row[year_index].strip() in years
            ]
            total_rows = [
                row
                for row in rows
                if any(value.strip().lower() in {"итого", "total"} for value in row)
            ]
            if len(total_rows) == 1:
                target_row = total_rows[0]
            elif len(rows) == 1:
                target_row = rows[0]
            else:
                continue

            candidates = []
            for index, header in enumerate(headers):
                header_terms = set(RagService._tokenize_bm25(header))
                if index == year_index or not header_terms.intersection(question_terms):
                    continue
                normalized_header = header.lower().replace("ё", "е").replace("_", " ")
                normalized_header = re.sub(r"[^а-яa-z0-9]+", " ", normalized_header).strip()
                exact_match = normalized_header in normalized_question
                candidates.append((int(exact_match), len(header_terms & question_terms), index))
            if not candidates:
                continue

            candidates.sort(reverse=True)
            if len(candidates) > 1 and candidates[0][:2] == candidates[1][:2]:
                continue
            value = target_row[candidates[0][2]].strip()
            if value:
                return f"В {next(iter(years))} году значение столбца «{headers[candidates[0][2]]}» — {value}."
        return None

    def _chunk_text(self, text: str, prefix: str = "") -> list[str]:
        tokens = self.encoder.encode(text, disallowed_special=())
        if not tokens:
            return []
        prefix_text = f"{prefix.rstrip()}\n" if prefix else ""
        prefix_tokens = self.encoder.encode(prefix_text, disallowed_special=())
        chunk_size = settings.CHUNK_SIZE - len(prefix_tokens)
        step = chunk_size - settings.CHUNK_OVERLAP
        if step <= 0:
            raise ValueError("CSV-заголовок не помещается в размер чанка")
        chunks = []
        start = 0
        while start < len(tokens):
            chunk = (
                prefix_text
                + self.encoder.decode(tokens[start : start + chunk_size]).strip()
            ).strip()
            if chunk:
                chunks.append(chunk)
            if start + chunk_size >= len(tokens):
                break
            start += step
        return chunks

    def _split_query(self, question: str) -> list[str]:
        tokens = self.encoder.encode(question, disallowed_special=())
        if not tokens:
            return []
        step = settings.MAX_QUERY_TOKENS - settings.QUERY_OVERLAP
        parts = []
        start = 0
        while start < len(tokens):
            parts.append(
                self.encoder.decode(tokens[start : start + settings.MAX_QUERY_TOKENS]).strip()
            )
            if start + settings.MAX_QUERY_TOKENS >= len(tokens):
                break
            start += step
        return parts

    def _focus_long_question(self, question: str) -> str:
        """Keep the request, not its oversized attached text, in the answer prompt."""
        first_paragraph = question.split("\n\n", maxsplit=1)[0].strip()
        focus = first_paragraph
        tokens = self.encoder.encode(focus, disallowed_special=())
        if len(tokens) > _MAX_ANSWER_QUESTION_TOKENS:
            question_mark = re.search(r"[?？]", focus)
            if question_mark:
                focus = focus[: question_mark.end()].strip()
                tokens = self.encoder.encode(focus, disallowed_special=())
            if len(tokens) > _MAX_ANSWER_QUESTION_TOKENS:
                focus = self.encoder.decode(tokens[:_MAX_ANSWER_QUESTION_TOKENS]).strip()
        return focus

    @staticmethod
    def _search_focus_question(question: str) -> str:
        question_mark = re.search(r"[?？]", question)
        if not question_mark:
            return question
        sentences = re.split(r"(?<=[.!?])\s+", question[: question_mark.end()].strip())
        return sentences[-1]

    def _embed(self, texts: list[str], timeout: float) -> list[list[float]]:
        response = self.client.embeddings.create(
            model=settings.EMBED_MODEL,
            input=texts,
            timeout=timeout,
        )
        return [item.embedding for item in response.data]

    @property
    def reranker_available(self) -> bool:
        """Whether the configured local reranker can be selected in the UI."""
        return self.reranker is not None

    def _search(
        self, query: str, deadline: float, search_mode: str
    ) -> list[dict[str, Any]]:
        if search_mode == "bm25":
            return self._bm25_candidates(query, settings.TOP_K)
        count = self.collection.count()
        if not count:
            return []
        embedding = self._embed([query], self._remaining(deadline))[0]
        use_reranker = search_mode == "hybrid_rerank"
        use_hybrid = search_mode in {"hybrid", "hybrid_rerank"}
        reranker = self.reranker if use_reranker else None
        if use_reranker and reranker is None:
            raise ValueError("Реранкер не включён или его локальная модель недоступна")
        candidate_count = settings.SEARCH_CANDIDATES
        if use_reranker:
            candidate_count = max(candidate_count, settings.RERANKER_CANDIDATES)
        candidate_count = min(candidate_count, count)
        result = self.collection.query(
            query_embeddings=[embedding],
            n_results=(
                candidate_count
                if use_hybrid
                else settings.TOP_K
            ),
            include=["documents", "metadatas", "distances"],
        )
        documents = result["documents"][0]
        metadatas = result["metadatas"][0]
        distances = result["distances"][0]
        vector_candidates = [
            {
                "id": chunk_id,
                "file": metadata["file"],
                "text": document,
                "score": 1.0 - distance,
                "distance": distance,
            }
            for chunk_id, document, metadata, distance in zip(
                result["ids"][0], documents, metadatas, distances
            )
        ]
        if not use_hybrid:
            candidates = vector_candidates
        else:
            candidates = self._rrf_fuse(
                vector_candidates,
                self._bm25_candidates(query, candidate_count),
                (
                    settings.RERANKER_CANDIDATES
                    if use_reranker
                    else settings.TOP_K
                ),
                settings.RRF_K,
            )
        if reranker is not None:
            rerank_query = self._search_focus_question(query)
            query_tokens = self.encoder.encode(
                rerank_query,
                disallowed_special=(),
            )
            if len(query_tokens) > settings.RERANKER_QUERY_MAX_TOKENS:
                rerank_query = self.encoder.decode(
                    query_tokens[: settings.RERANKER_QUERY_MAX_TOKENS]
                ).strip()
            return reranker.rerank(rerank_query, candidates, settings.TOP_K)
        return candidates

    def _rebuild_bm25_index(self) -> None:
        """Build the lexical index from exactly the chunks stored in Chroma."""
        stored = self.collection.get(include=["documents", "metadatas"])
        self.bm25_ids = stored["ids"]
        self.bm25_documents = stored["documents"] or []
        self.bm25_metadatas = stored["metadatas"] or []
        tokenized_documents = [
            self._tokenize_bm25(document) for document in self.bm25_documents
        ]
        self.bm25_index = (
            BM25Okapi(tokenized_documents)
            if tokenized_documents and any(tokenized_documents)
            else None
        )
        LOGGER.info("BM25-индекс построен: чанков %d", len(self.bm25_ids))

    def _bm25_candidates(
        self, query: str, limit: int
    ) -> list[dict[str, Any]]:
        """Return the highest-scoring lexical candidates with nonzero matches."""
        if self.bm25_index is None:
            return []
        query_tokens = self._tokenize_bm25(query)
        if not query_tokens:
            return []
        scores = self.bm25_index.get_scores(query_tokens)
        ranked_indexes = sorted(
            range(len(scores)), key=lambda index: scores[index], reverse=True
        )
        candidates = []
        for index in ranked_indexes:
            if scores[index] <= 0 or len(candidates) >= limit:
                break
            candidates.append(
                {
                    "id": self.bm25_ids[index],
                    "file": self.bm25_metadatas[index]["file"],
                    "text": self.bm25_documents[index],
                    "score": float(scores[index]),
                }
            )
        return candidates

    @staticmethod
    def _tokenize_bm25(text: str) -> list[str]:
        """Stem Russian words locally; retain Latin identifiers and numbers."""
        tokens = _TOKEN_PATTERN.findall(text.lower().replace("ё", "е"))
        return [
            _RUSSIAN_STEMMER.stem(token)
            if _RUSSIAN_TOKEN_PATTERN.fullmatch(token)
            else token
            for token in tokens
        ]

    @staticmethod
    def _rrf_fuse(
        vector_candidates: list[dict[str, Any]],
        bm25_candidates: list[dict[str, Any]],
        top_k: int,
        rrf_k: int = 60,
    ) -> list[dict[str, Any]]:
        """Fuse ranked lists using one-based Reciprocal Rank Fusion positions."""
        fused: dict[str, dict[str, Any]] = {}
        for candidates in (vector_candidates, bm25_candidates):
            seen: set[str] = set()
            for rank, candidate in enumerate(candidates, start=1):
                chunk_id = candidate["id"]
                if chunk_id in seen:
                    continue
                seen.add(chunk_id)
                item = fused.setdefault(
                    chunk_id,
                    {
                        "id": chunk_id,
                        "file": candidate["file"],
                        "text": candidate["text"],
                        "score": 0.0,
                    },
                )
                item["score"] += 1.0 / (rrf_k + rank)
        return sorted(
            fused.values(), key=lambda item: item["score"], reverse=True
        )[:top_k]

    @staticmethod
    def _merge_matches(
        matches_by_part: list[list[dict[str, Any]]],
        primary_limit: int = 0,
    ) -> list[dict[str, Any]]:
        if primary_limit and matches_by_part:
            primary = matches_by_part[0]
            supplementary = RagService._merge_matches(matches_by_part[1:])
            selected = primary[:primary_limit]
            seen = {match["id"] for match in selected}
            for match in supplementary:
                if match["id"] not in seen:
                    selected.append(match)
                    seen.add(match["id"])
                if len(selected) >= settings.TOP_K:
                    break
            for match in primary[primary_limit:]:
                if match["id"] not in seen:
                    selected.append(match)
                    seen.add(match["id"])
                if len(selected) >= settings.TOP_K:
                    break
            return selected[: settings.TOP_K]

        best_by_chunk: dict[str, dict[str, Any]] = {}
        for matches in matches_by_part:
            for match in matches:
                key = match["id"]
                if key not in best_by_chunk or match["score"] > best_by_chunk[key]["score"]:
                    best_by_chunk[key] = match
        return sorted(
            best_by_chunk.values(), key=lambda item: item["score"], reverse=True
        )[: settings.TOP_K]

    @staticmethod
    def _remaining(deadline: float) -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Обработка запроса превысила лимит времени")
        return remaining
