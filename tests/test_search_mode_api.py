"""Tests for request-local search-mode selection."""

import json
import unittest
from unittest.mock import patch

from starlette.requests import Request

from main import app, ask, capabilities


class FakeRagService:
    def __init__(self, reranker_available: bool) -> None:
        self.reranker_available = reranker_available
        self.calls = []

    def answer(self, question: str, search_mode: str):
        self.calls.append((question, search_mode))
        return "answer", [], [], []


class SearchModeApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.service = FakeRagService(reranker_available=True)
        app.state.rag_service = self.service

    @staticmethod
    def request(method: str, path: str) -> Request:
        return Request(
            {
                "type": "http",
                "method": method,
                "path": path,
                "headers": [],
                "query_string": b"",
                "app": app,
            }
        )

    def test_capabilities_report_reranker_availability(self) -> None:
        response = capabilities(self.request("GET", "/capabilities"))
        body = json.loads(response.body)

        self.assertTrue(body["reranker_available"])

    def test_ask_passes_selected_mode_and_keeps_plain_text_response(self) -> None:
        with patch("main._record_request"):
            response = ask(
                self.request("POST", "/ask"),
                "Question?",
                "hybrid_rerank",
            )

        self.assertEqual(self.service.calls, [("Question?", "hybrid_rerank")])
        self.assertEqual(response.body, b"answer")
        self.assertTrue(response.headers["content-type"].startswith("text/plain"))

    def test_ask_passes_bm25_mode(self) -> None:
        with patch("main._record_request"):
            response = ask(
                self.request("POST", "/ask"),
                "Question?",
                "bm25",
            )

        self.assertEqual(self.service.calls, [("Question?", "bm25")])
        self.assertEqual(response.body, b"answer")

    def test_ask_rejects_reranker_when_unavailable(self) -> None:
        self.service.reranker_available = False
        response = ask(
            self.request("POST", "/ask"),
            "Question?",
            "hybrid_rerank",
        )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(self.service.calls, [])


if __name__ == "__main__":
    unittest.main()
