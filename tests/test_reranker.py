"""Tests for local reranking and its hybrid-search integration."""

import time
import unittest
from unittest.mock import patch

import tiktoken

from rag_service import RagService
from reranker import CrossEncoderReranker


class CrossEncoderRerankerTests(unittest.TestCase):
    def test_rerank_sorts_by_model_score_and_keeps_source_fields(self) -> None:
        class FakeModel:
            def predict(self, pairs, batch_size, show_progress_bar):
                self.pairs = pairs
                return [0.2, 0.9, 0.5]

        reranker = object.__new__(CrossEncoderReranker)
        reranker.model = FakeModel()
        reranker.batch_size = 4
        candidates = [
            {"id": "a", "file": "a.md", "text": "A", "score": 0.02},
            {"id": "b", "file": "b.md", "text": "B", "score": 0.03},
            {"id": "c", "file": "c.md", "text": "C", "score": 0.01},
        ]

        results = reranker.rerank("question", candidates, top_k=2)

        self.assertEqual([item["id"] for item in results], ["b", "c"])
        self.assertEqual(results[0]["rrf_score"], 0.03)
        self.assertEqual(results[0]["score"], 0.9)
        self.assertEqual(
            reranker.model.pairs,
            [("question", "A"), ("question", "B"), ("question", "C")],
        )

    def test_search_reranks_extended_hybrid_pool_before_final_top_k(self) -> None:
        class FakeCollection:
            def count(self):
                return 10

            def query(self, query_embeddings, n_results, include):
                self.n_results = n_results
                candidates = [
                    {
                        "id": f"v{index}",
                        "document": f"vector {index}",
                        "metadata": {"file": "docs.md"},
                        "distance": index / 10,
                    }
                    for index in range(n_results)
                ]
                return {
                    "ids": [[item["id"] for item in candidates]],
                    "documents": [[item["document"] for item in candidates]],
                    "metadatas": [[item["metadata"] for item in candidates]],
                    "distances": [[item["distance"] for item in candidates]],
                }

        class FakeReranker:
            def rerank(self, query, candidates, top_k):
                self.query = query
                self.candidate_count = len(candidates)
                self.top_k = top_k
                self.candidate_ids = [item["id"] for item in candidates]
                return list(reversed(candidates))[:top_k]

        service = RagService.__new__(RagService)
        service.collection = FakeCollection()
        service._embed = lambda texts, timeout: [[0.0]]
        service._bm25_candidates = lambda query, limit: [
            {
                "id": f"b{index}",
                "file": "docs.md",
                "text": f"bm25 {index}",
                "score": float(limit - index),
            }
            for index in range(limit)
        ]
        service.encoder = tiktoken.get_encoding("cl100k_base")
        service.reranker = FakeReranker()

        with (
            patch("settings.SEARCH_CANDIDATES", 2),
            patch("settings.RERANKER_CANDIDATES", 4),
            patch("settings.TOP_K", 2),
            patch("settings.RERANKER_QUERY_MAX_TOKENS", 128),
            patch("settings.RRF_K", 60),
        ):
            results = service._search(
                "What is the answer?",
                time.monotonic() + 30,
                "hybrid_rerank",
            )

        self.assertEqual(service.collection.n_results, 4)
        self.assertEqual(service.reranker.candidate_count, 4)
        self.assertEqual(service.reranker.top_k, 2)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["id"], service.reranker.candidate_ids[-1])

    def test_answer_uses_selected_mode_per_request(self) -> None:
        service = RagService.__new__(RagService)
        service.reranker = object()
        service._split_query = lambda question: [question]
        selected_modes = []
        service._search = lambda query, deadline, mode: selected_modes.append(mode) or []

        for mode in ("simple", "bm25", "hybrid", "hybrid_rerank"):
            service.answer("Question?", mode)

        self.assertEqual(
            selected_modes,
            ["simple", "bm25", "hybrid", "hybrid_rerank"],
        )


if __name__ == "__main__":
    unittest.main()
