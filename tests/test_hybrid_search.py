"""Unit tests for hybrid retrieval helpers."""

import time
import unittest
from unittest.mock import Mock, patch

import tiktoken

from rag_service import RagService


class HybridSearchTests(unittest.TestCase):
    def test_bm25_search_skips_vector_embedding_and_query(self) -> None:
        service = RagService.__new__(RagService)
        service.collection = Mock()
        service._embed = Mock(side_effect=AssertionError("unexpected embedding"))
        expected = [{"id": "bm25", "file": "facts.md", "text": "fact", "score": 1.0}]
        service._bm25_candidates = Mock(return_value=expected)

        with patch("settings.TOP_K", 3):
            results = service._search("question", time.monotonic() + 30, "bm25")

        self.assertEqual(results, expected)
        service._bm25_candidates.assert_called_once_with("question", 3)
        service._embed.assert_not_called()
        service.collection.query.assert_not_called()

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

    def test_long_question_focus_excludes_attached_text_from_answer_prompt(self) -> None:
        service = RagService.__new__(RagService)
        service.encoder = tiktoken.get_encoding("cl100k_base")
        question = (
            "Сколько ночей было отработано на Отрезке-3М в 2016 году? "
            "Дневник прилагаю.\n\n"
            + "Погодные записи за 2023 год.\n" * 1000
        )

        focus = service._focus_long_question(question)

        self.assertIn("Сколько ночей", focus)
        self.assertIn("Дневник прилагаю", focus)
        self.assertNotIn("Погодные записи", focus)

    def test_long_search_focus_stops_at_question_mark(self) -> None:
        focus = RagService._search_focus_question(
            "Здравствуйте! Вопрос к институту такой. "
            "Сколько ночей было отработано? Дневник прилагаю."
        )

        self.assertEqual(focus, "Сколько ночей было отработано?")

    def test_csv_chunks_repeat_the_header(self) -> None:
        service = RagService.__new__(RagService)
        service.encoder = tiktoken.get_encoding("cl100k_base")
        body = "\n".join(f"2016,месяц{index},15,10" for index in range(300))

        chunks = service._chunk_text(body, prefix="год,месяц,запланировано,отработано")

        self.assertGreater(len(chunks), 1)
        self.assertTrue(
            all(
                chunk.startswith("год,месяц,запланировано,отработано\n")
                for chunk in chunks
            )
        )

    def test_long_query_merge_reserves_primary_question_results(self) -> None:
        primary = [{"id": "answer", "file": "facts.csv", "text": "answer", "score": 0.02}]
        supplementary = [
            {"id": f"noise-{index}", "file": "noise.md", "text": "noise", "score": 0.9}
            for index in range(8)
        ]

        results = RagService._merge_matches(
            [primary, supplementary],
            primary_limit=1,
        )

        self.assertEqual(results[0]["id"], "answer")

    def test_csv_answer_extraction_uses_matching_year_and_column(self) -> None:
        found = [
            {
                "file": "observations.csv",
                "text": (
                    "год,месяц,запланировано_ночей,отработано\n"
                    "2016,ИТОГО,262,205\n"
                ),
            }
        ]

        answer = RagService._extract_csv_answer(
            "Сколько ночей было отработано на телескопе в 2016 году?",
            found,
        )

        self.assertEqual(
            answer,
            "В 2016 году значение столбца «отработано» — 205.",
        )


if __name__ == "__main__":
    unittest.main()
