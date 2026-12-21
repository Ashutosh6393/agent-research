import os
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command


class PhaseOneGraphTests(unittest.TestCase):
    def test_graph_imports_without_keys_or_environment_file(self):
        code = """
from unittest.mock import patch

with patch('dotenv.load_dotenv', side_effect=AssertionError('Read .env')):
    from src.agent import graph as preview
    from src.answering_questions import question_answer_graph as interview
    from src.deep_agent import graph as full
for graph in (preview, interview, full):
    assert graph.get_graph().nodes
"""
        environment = {
            key: value for key, value in os.environ.items() if "API_KEY" not in key.upper()
        }
        result = subprocess.run(
            [sys.executable, "-c", code],
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_analyst_preview_needs_one_approval(self):
        model = Mock()
        model.return_value = model
        model.with_structured_output.return_value.invoke.return_value = {
            "analysts": [{
                "name": "Sample Analyst",
                "affiliation": "Sample Newsroom",
                "role": "Researcher",
                "description": "Check a news report.",
            }]
        }
        with (
            patch.dict(os.environ, {
                "XAI_API_KEY": "offline-placeholder",
                "TAVILY_API_KEY": "offline-placeholder",
                "LANGSMITH_TRACING": "false",
                "LANGSMITH_TRACING_V2": "false",
                "LANGCHAIN_TRACING_V2": "false",
            }),
            patch("dotenv.load_dotenv", return_value=False),
            patch("socket.socket.connect", side_effect=AssertionError("Network call")),
        ):
            from src.agent import graph

            search = Mock()
            config = {"configurable": {"thread_id": "preview-phase-one"}}
            with (
                patch.object(graph, "checkpointer", InMemorySaver()),
                patch("src.utils.nodes.llm", model),
                patch("src.utils.nodes.tavily_search", search),
            ):
                paused = graph.invoke({"topic": "Rail service", "max_analysts": 1}, config)
                self.assertEqual(len(paused.get("__interrupt__", ())), 1)
                self.assertEqual(paused["__interrupt__"][0].value["analysts"][0]["name"], "Sample Analyst")
                finished = graph.invoke(Command(resume="approved"), config)
                self.assertFalse(finished.get("__interrupt__"))
                self.assertFalse(graph.get_state(config).next)
            self.assertEqual(search.mock_calls, [])
