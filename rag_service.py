"""Document indexing, vector retrieval, and answer generation."""

import hashlib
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

LOGGER = logging.getLogger(__name__)
_TOKEN_PATTERN = re.compile(r"[а-яё]+|[a-z0-9]+")
_RUSSIAN_TOKEN_PATTERN = re.compile(r"[а-яё]+")
_RUSSIAN_STEMMER = SnowballStemmer("russian")
SYSTEM_PROMPT = f"""Ты отвечаешь на вопросы только по переданному контексту документов.
Пиши по-русски. Не добавляй сведения, которых нет в контексте.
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
            for number, content in enumerate(self._chunk_text(text), start=0):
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
        if settings.SEARCH_MODE == "hybrid":
            self._rebuild_bm25_index()
        LOGGER.info(
            "Индексация завершена: режим %s, документов с чанками %d, обновлено чанков %d, удалено %d",
            settings.SEARCH_MODE,
            len({chunk[1] for chunk in chunks}),
            len(changed),
            len(stale_ids),
        )

    def answer(
        self, question: str
    ) -> tuple[str, list[str], list[dict[str, Any]], list[str]]:
        """Search each bounded query segment and generate a grounded answer."""
        deadline = time.monotonic() + settings.REQUEST_TIMEOUT_SECONDS
        query_parts = self._split_query(question)
        matches_by_part = [
            self._search(part, deadline) for part in query_parts
        ]
        found = self._merge_matches(matches_by_part)
        prompts: list[str] = []
        answers: list[str] = []

        for part in query_parts:
            context = "\n\n".join(
                f"[Файл: {item['file']}]\n{item['text']}" for item in found
            )
            user_prompt = (
                f"Вопрос:\n{part}\n\nКонтекст документов:\n{context}\n\n"
                "Ответь на вопрос только по этому контексту."
            )
            prompts.append(user_prompt)
            if not found:
                continue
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
            answers.append(answer)

        if not answers or all(
            answer.startswith(settings.NO_ANSWER) for answer in answers
        ):
            return settings.NO_ANSWER, query_parts, found, prompts
        non_refusals = [
            answer
            for answer in answers
            if not answer.startswith(settings.NO_ANSWER)
        ]
        unique_sources = list(dict.fromkeys(item["file"] for item in found))
        answer = "\n\n".join(
            re.sub(
                r"\n*(?:источники|файлы-источники)\s*:\s*.*$",
                "",
                item,
                flags=re.IGNORECASE | re.DOTALL,
            ).strip()
            for item in non_refusals
        )
        answer += "\n\nИсточники:\n" + "\n".join(
            f"- {source}" for source in unique_sources
        )
        return answer, query_parts, found, prompts

    def _chunk_text(self, text: str) -> list[str]:
        tokens = self.encoder.encode(text, disallowed_special=())
        if not tokens:
            return []
        step = settings.CHUNK_SIZE - settings.CHUNK_OVERLAP
        chunks = []
        start = 0
        while start < len(tokens):
            chunk = self.encoder.decode(tokens[start : start + settings.CHUNK_SIZE]).strip()
            if chunk:
                chunks.append(chunk)
            if start + settings.CHUNK_SIZE >= len(tokens):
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

    def _embed(self, texts: list[str], timeout: float) -> list[list[float]]:
        response = self.client.embeddings.create(
            model=settings.EMBED_MODEL,
            input=texts,
            timeout=timeout,
        )
        return [item.embedding for item in response.data]

    def _search(self, query: str, deadline: float) -> list[dict[str, Any]]:
        count = self.collection.count()
        if not count:
            return []
        embedding = self._embed([query], self._remaining(deadline))[0]
        candidate_count = min(settings.SEARCH_CANDIDATES, count)
        result = self.collection.query(
            query_embeddings=[embedding],
            n_results=(
                candidate_count if settings.SEARCH_MODE == "hybrid" else settings.TOP_K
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
        if settings.SEARCH_MODE == "simple":
            return vector_candidates
        return self._rrf_fuse(
            vector_candidates,
            self._bm25_candidates(query, candidate_count),
            settings.TOP_K,
            settings.RRF_K,
        )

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
    ) -> list[dict[str, Any]]:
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
