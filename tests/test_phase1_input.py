import os
import unittest
from unittest.mock import Mock, patch

from langgraph.checkpoint.memory import InMemorySaver


class PhaseOneInputTests(unittest.TestCase):
    def test_blank_topic_stops_before_model_call(self):
        model = Mock()
        model.with_structured_output.return_value.invoke.return_value = {
            "analysts": [
                {
                    "name": "Sample Analyst",
                    "affiliation": "Sample Newsroom",
                    "role": "Researcher",
                    "description": "Check the source of a news report.",
                }
            ]
        }
        search = Mock()
        offline_environment = {
            "XAI_API_KEY": "offline-placeholder",
            "TAVILY_API_KEY": "offline-placeholder",
            "LANGSMITH_TRACING": "false",
            "LANGSMITH_TRACING_V2": "false",
            "LANGCHAIN_TRACING_V2": "false",
        }

        # The current graph constructs clients on import. Use placeholders and block network access.
        with (
            patch.dict(os.environ, offline_environment),
            patch("dotenv.load_dotenv", return_value=False),
            patch("socket.socket.connect", side_effect=AssertionError("Network call")),
            patch("socket.socket.connect_ex", side_effect=AssertionError("Network call")),
        ):
            from src.deep_agent import builder

            with (
                patch("src.utils.nodes.llm", model),
                patch("src.utils.nodes.tavily_search", search),
            ):
                graph = builder.compile(checkpointer=InMemorySaver())
                with self.assertRaisesRegex(ValueError, "topic must not be blank"):
                    graph.invoke(
                        {"topic": "   ", "max_analysts": 1},
                        {"configurable": {"thread_id": "blank-topic-test"}},
                    )

        self.assertEqual(model.mock_calls, [])
        self.assertEqual(search.mock_calls, [])
