import unittest
from unittest.mock import Mock, patch

from langchain.messages import AIMessage, HumanMessage
from langsmith import tracing_context

from src.answering_questions import build_interview_graph
from src.utils.nodes import search_web
from src.utils.states import SearchQuery


class PhaseThreeSearchTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(tracing_context(enabled=False))
        for target in ("dotenv.load_dotenv", "socket.getaddrinfo", "socket.socket.connect", "socket.socket.connect_ex"):
            self.enterContext(patch(target, side_effect=AssertionError(f"Offline: {target}")))

    def run_interview(self, results, queries=("rail pause",)):
        model = Mock()
        model.with_structured_output.return_value.invoke.side_effect = [SearchQuery(search_query=q) for q in queries]

        def reply(messages):
            if messages[0].content.startswith("You are an analyst tasked"):
                return AIMessage(content="What does the notice say?")
            return AIMessage(content="Read the notice.")

        model.invoke.side_effect = reply
        search = Mock()
        search.invoke.side_effect = results
        graph = build_interview_graph(model=model, search=search).compile()
        state = graph.invoke({
            "analyst": {"name": "Sample", "affiliation": "Sample", "role": "Analyst", "description": "Rail pause"},
            "messages": [HumanMessage(content="Review rail notices")],
            "max_num_turns": len(queries),
        })
        return state, search

    def test_blank_query_never_calls_search(self):
        for query in ("  ", "rail\nnotice", "a" * 301):
            with self.subTest(query=query):
                state, search = self.run_interview([{"results": []}], (query,))
                search.invoke.assert_not_called()
                self.assertEqual(state["stop_reason"], "invalid_query")
                self.assertEqual(state["budget"]["used"]["search_calls"], 0)

    def test_missing_or_non_text_model_query_never_calls_search(self):
        for raw_reply in ({}, {"search_query": 4}, None):
            with self.subTest(raw_reply=raw_reply):
                model, search = Mock(), Mock()
                model.with_structured_output.return_value.invoke.return_value = raw_reply
                result = search_web({"messages": [HumanMessage(content="Review rail notices")]},
                                    model=model, search=search)
                self.assertEqual(result["stop_reason"], "invalid_query")
                search.invoke.assert_not_called()

    def test_bad_search_reply_is_reported_as_a_failure(self):
        for response, expected in (({"error": "Unavailable"}, "search_failed"),
                                   ({"results": []}, "no_results"),
                                   ({"results": [{"content": "No URL"}]}, "no_usable_sources")):
            with self.subTest(response=response):
                state, _ = self.run_interview([response])
                self.assertEqual(state.get("search_status"), expected)
                self.assertEqual(state["budget"]["used"]["search_calls"], 1)

    def test_provider_error_takes_precedence_over_empty_results(self):
        state, _ = self.run_interview([{"results": [], "error": "Provider unavailable"}])
        self.assertEqual(state["search_status"], "search_failed")
        self.assertEqual(state["budget"]["used"]["search_calls"], 1)

    def test_tracking_links_merge_without_counting_as_two_sources(self):
        state, search = self.run_interview([
            {"results": [
                {"url": "https://RAIL.example/notice?edition=1&utm_source=feed#top", "content": "First excerpt."},
                {"url": "https://rail.example/notice?edition=1", "content": "First excerpt."},
                {"url": "https://rail.example/notice?edition=2", "content": "A different document."},
            ]},
            {"results": [{"url": "https://rail.example/notice?edition=1#later", "content": "Second excerpt."}]},
        ], ("rail pause", "follow-up notice"))
        self.assertEqual(search.invoke.call_count, 2)
        records = state.get("sources", [])
        self.assertEqual([(source["id"], source["url"]) for source in records], [
            ("A1-S1", "https://rail.example/notice?edition=1"),
            ("A1-S2", "https://rail.example/notice?edition=2"),
        ])
        self.assertEqual(records[0]["excerpts"], ["First excerpt.", "Second excerpt."])
        self.assertTrue(records[0]["retrieved_at"])
        self.assertEqual(" ".join(state["context"]).count("First excerpt."), 1)

    def test_only_absolute_public_http_links_become_sources(self):
        rejected = ("file:///local.txt", "https://localhost/note", "http://127.0.0.1/note",
                    "https://user@rail.example/note", "/notice", "https://rail.example/a\nb")
        state, _ = self.run_interview([{"results": [
            *({"url": link, "content": "Unusable link."} for link in rejected),
            {"url": "https://rail.example/note", "title": "Notice", "content": "Usable link."},
        ]}])
        self.assertEqual([source["url"] for source in state.get("sources", [])], ["https://rail.example/note"])
        self.assertEqual(state["sources"][0]["title"], "Notice")
        self.assertNotIn("Unusable link", " ".join(state["context"]))
