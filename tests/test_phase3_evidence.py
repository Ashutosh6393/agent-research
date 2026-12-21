import unittest
from unittest.mock import Mock, patch

from langchain.messages import AIMessage, HumanMessage
from langsmith import tracing_context

from src.answering_questions import build_interview_graph
from src.utils.states import SearchQuery


class PhaseThreeEvidenceTests(unittest.TestCase):
    def test_search_keeps_valid_rows_when_one_row_is_malformed(self):
        model = Mock()
        model.with_structured_output.return_value.invoke.return_value = SearchQuery(
            search_query="rail service pause and bus routes",
        )
        section = "The notice dates the pause and the update describes the replacement bus."
        model.invoke.side_effect = [
            AIMessage(content="What does each notice confirm? Thank you so much for your help!"),
            AIMessage(content="The notices describe the service pause and replacement bus."),
            AIMessage(content=section),
        ]
        search = Mock()
        search.invoke.return_value = {"results": [
            {"url": "https://rail.example/notice", "content": "Service paused on May 3."},
            {"content": "This row has no source link."},
            {"url": "https://rail.example/bus", "content": "Buses will serve both closed stations."},
        ]}

        with (
            tracing_context(enabled=False),
            patch("dotenv.load_dotenv", side_effect=AssertionError("Read .env")),
            patch("socket.getaddrinfo", side_effect=AssertionError("Network lookup")),
            patch("socket.socket.connect", side_effect=AssertionError("Network call")),
            patch("socket.socket.connect_ex", side_effect=AssertionError("Network call")),
        ):
            graph = build_interview_graph(model=model, search=search).compile()
            result = graph.invoke({
                "analyst": {
                    "name": "Sample Analyst",
                    "affiliation": "Sample Newsroom",
                    "role": "Researcher",
                    "description": "Check the notices about the rail pause.",
                },
                "messages": [HumanMessage(content="What do the rail notices say?")],
            })

        self.assertEqual(result["sections"], [section])
        evidence_prompt = model.invoke.call_args.args[0][-1].content
        self.assertIn("Service paused on May 3.", evidence_prompt)
        self.assertIn("Buses will serve both closed stations.", evidence_prompt)
        self.assertNotIn("This row has no source link.", evidence_prompt)
        search.invoke.assert_called_once()
