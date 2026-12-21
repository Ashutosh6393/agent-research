import unittest
from unittest.mock import Mock, patch

from langchain.messages import AIMessage, HumanMessage
from langsmith import tracing_context

from src.answering_questions import build_interview_graph
from src.utils.states import SearchQuery


class PhaseTwoBoundsTests(unittest.TestCase):
    def test_two_search_branches_do_not_call_the_same_query_twice(self):
        model = Mock()
        query_model = model.with_structured_output.return_value
        query_model.invoke.return_value = SearchQuery(search_query="rail pause")
        section = "The timetable confirms the rail pause."
        model.invoke.side_effect = [
            AIMessage(content="What does the timetable say? Thank you so much for your help!"),
            AIMessage(content="The timetable confirms the pause."),
            AIMessage(content=section),
        ]
        search = Mock()
        search.invoke.return_value = {"results": [{
            "url": "https://rail.example/timetable",
            "content": "Rail service is paused.",
        }]}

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
                    "description": "Check the rail pause.",
                },
                "messages": [HumanMessage(content="Find out why the train stopped.")],
            })

        self.assertEqual(result["sections"], [section])
        self.assertEqual((query_model.invoke.call_count, search.invoke.call_count), (1, 1))
        search.invoke.assert_called_once_with({"query": "rail pause"})
