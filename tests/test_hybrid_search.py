"""Unit tests for hybrid retrieval helpers."""

import unittest

from rag_service import RagService


class HybridSearchTests(unittest.TestCase):
    def test_rrf_combines_ranks_and_deduplicates_by_chunk_id(self) -> None:
        vector = [
            {"id": "a", "file": "a.md", "text": "A", "score": 0.9},
            {"id": "b", "file": "b.md", "text": "B", "score": 0.8},
        ]
        bm25 = [
            {"id": "b", "file": "b.md", "text": "B", "score": 4.0},
            {"id": "c", "file": "c.md", "text": "C", "score": 3.0},
        ]

        results = RagService._rrf_fuse(vector, bm25, top_k=3)

        self.assertEqual([item["id"] for item in results], ["b", "a", "c"])
        self.assertEqual(len({item["id"] for item in results}), 3)
        self.assertAlmostEqual(results[0]["score"], 1 / 62 + 1 / 61)

    def test_rrf_respects_top_k(self) -> None:
        candidates = [
            {"id": str(index), "file": "docs.md", "text": str(index), "score": 1.0}
            for index in range(5)
        ]

        results = RagService._rrf_fuse(candidates, [], top_k=2)

        self.assertEqual([item["id"] for item in results], ["0", "1"])

    def test_bm25_tokenizer_stems_russian_and_keeps_identifiers(self) -> None:
        tokenize = RagService._tokenize_bm25

        self.assertEqual(
            tokenize("Наблюдения наблюдателями ёлка Qwen-3 2022"),
            tokenize("Наблюдений наблюдателя елка qwen 3 2022"),
        )


if __name__ == "__main__":
    unittest.main()
