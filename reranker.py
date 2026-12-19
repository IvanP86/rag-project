"""Local cross-encoder reranking for retrieved document chunks."""

import math
from pathlib import Path
from typing import Any


class CrossEncoderReranker:
    """Score query/chunk pairs with a locally cached cross-encoder model."""

    def __init__(
        self,
        model_path: Path,
        batch_size: int,
        max_length: int,
    ) -> None:
        if not (model_path / "config.json").is_file():
            raise FileNotFoundError(
                f"Локальная модель реранкера не найдена: {model_path}"
            )
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as error:
            raise RuntimeError(
                "Для реранкера установите зависимости sentence-transformers"
            ) from error

        self.model = CrossEncoder(
            str(model_path),
            device="cpu",
            max_length=max_length,
            local_files_only=True,
        )
        self.batch_size = batch_size

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Return the highest-scoring candidate chunks for a query."""
        if not candidates or top_k <= 0:
            return []

        scores = self.model.predict(
            [(query, candidate["text"]) for candidate in candidates],
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        score_values = scores.tolist() if hasattr(scores, "tolist") else list(scores)
        if len(score_values) != len(candidates):
            raise ValueError("Реранкер вернул число оценок, не совпадающее с кандидатами")

        ranked = []
        for candidate, score in zip(candidates, score_values):
            if hasattr(score, "item"):
                score = score.item()
            score = float(score)
            if not math.isfinite(score):
                raise ValueError("Реранкер вернул некорректную оценку")
            ranked.append(
                {
                    **candidate,
                    "rrf_score": candidate["score"],
                    "score": score,
                }
            )
        return sorted(ranked, key=lambda item: item["score"], reverse=True)[:top_k]
