import contextlib
import io
import json
import os
import sys
import unittest
from unittest.mock import Mock, patch

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.types import Command
from langsmith import tracing_context

from main import main
from src.agent import graph as preview
from src.utils.objects import Analyst, Perspectives


class PhaseTwoDemoTests(unittest.TestCase):
    def setUp(self):
        environment = {key: value for key, value in os.environ.items() if "API_KEY" not in key.upper()}
        environment["LANGSMITH_TRACING"] = "true"
        self.enterContext(patch.dict(os.environ, environment, clear=True))
        for target in ("dotenv.load_dotenv", "socket.getaddrinfo", "socket.socket.connect", "socket.socket.connect_ex"):
            self.enterContext(patch(target, side_effect=AssertionError(f"Offline: {target}")))

    def test_offline_limit_cases_produce_partial_briefs(self):
        for case, reason in (("repeated-search", "repeated_search"), ("deadline", "deadline")):
            with self.subTest(case=case):
                output, events = io.StringIO(), io.StringIO()
                with (
                    patch.object(sys, "argv", ["main.py", "--offline", "--case", case]),
                    contextlib.redirect_stdout(output),
                    contextlib.redirect_stderr(events),
                ):
                    self.assertEqual(main(), 0)
                self.assertIn("Partial brief", output.getvalue())
                self.assertIn(f"Reason: {reason}", output.getvalue())
                self.assertIn("https://rail.example/service-notice", output.getvalue())
                last_event = json.loads(events.getvalue().splitlines()[-1])
                self.assertEqual(last_event["outcome"], "partial")
                self.assertEqual(last_event["error_label"], reason)
                self.assertEqual(last_event["usage"]["search_calls"], 1)

    def test_preview_also_stops_after_two_revisions(self):
        model = Mock()
        model.return_value = model
        model.with_structured_output.return_value.invoke.return_value = Perspectives(analysts=[Analyst(
            name="Sample Analyst", affiliation="Sample Newsroom", role="Researcher", description="Rail events",
        )])
        serde = JsonPlusSerializer(allowed_msgpack_modules=[(Analyst.__module__, Analyst.__name__)])
        config = {"configurable": {"thread_id": "preview-revision-limit"}, "recursion_limit": 50}
        with (
            tracing_context(enabled=False),
            patch.object(preview, "checkpointer", InMemorySaver(serde=serde)),
            patch("src.utils.nodes.llm", model),
        ):
            preview.invoke({"topic": "Rail service", "max_analysts": 1}, config)
            for _ in range(3):
                result = preview.invoke(Command(resume="Revise"), config)
        self.assertFalse(result.get("__interrupt__"))
        self.assertEqual(result["stop_reason"], "revision_limit")
        self.assertEqual(model.with_structured_output.return_value.invoke.call_count, 3)
