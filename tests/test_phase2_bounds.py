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

    def test_repeated_query_across_turns_keeps_first_search_result(self):
        model = Mock()
        query_model = model.with_structured_output.return_value
        query_model.invoke.side_effect = [
            SearchQuery(search_query=" Rail   Pause "),
            SearchQuery(search_query="rail pause"),
        ]
        section = "The timetable confirms the rail pause."

        def reply(messages):
            instruction = messages[0].content
            if instruction.startswith("You are an analyst tasked"):
                return AIMessage(content="What else does the timetable say?")
            if instruction.startswith("You are an expert being interviewed"):
                return AIMessage(content="The timetable confirms the pause.")
            return AIMessage(content=section)

        model.invoke.side_effect = reply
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

        self.assertEqual(search.invoke.call_count, 1)
        self.assertEqual(result["stop_reason"], "repeated_search")
        self.assertEqual(len(result["context"]), 1)
        self.assertEqual(result["sections"], [section])
