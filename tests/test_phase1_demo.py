import io
import json
import os
import subprocess
import sys
import unittest
from unittest.mock import Mock


class PhaseOneDemoTests(unittest.TestCase):
    def test_offline_cli_runs_without_keys_or_network(self):
        code = """
import runpy
import sys
from unittest.mock import patch

sys.argv = ['main.py', '--offline', '--case', 'train-pause']
with (
    patch('dotenv.load_dotenv', side_effect=AssertionError('Read .env')),
    patch('socket.getaddrinfo', side_effect=AssertionError('Network call')),
    patch('socket.socket.connect', side_effect=AssertionError('Network call')),
    patch('socket.socket.connect_ex', side_effect=AssertionError('Network call')),
):
    runpy.run_path('main.py', run_name='__main__')
"""
        environment = {
            key: value for key, value in os.environ.items() if "API_KEY" not in key.upper()
        }
        environment["LANGSMITH_TRACING"] = "true"
        result = subprocess.run(
            [sys.executable, "-c", code], env=environment,
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("https://rail.example/service-notice", result.stdout)
        self.assertIn("The cause is unconfirmed.", result.stdout)
        self.assertIn("Offline checks: passed", result.stdout)
        events = [json.loads(line) for line in result.stderr.splitlines()]
        self.assertEqual([event["event"] for event in events], ["start", "pause", "resume", "finish"])

    def test_full_run_waits_then_returns_a_cited_brief(self):
        from src.offline import run_offline_case
        from src.offline_cases import CASES

        event_output = io.StringIO()
        search = Mock()

        def check_review_before_search(_query):
            events = [json.loads(line)["event"] for line in event_output.getvalue().splitlines()]
            self.assertEqual(events, ["start", "pause", "resume"])
            return {"results": list(CASES["train-pause"].sources)}

        search.invoke.side_effect = check_review_before_search
        ticks = iter((0.0, 0.0, 0.125, 0.25, 0.5))
        report = run_offline_case("train-pause", event_output=event_output, search=search,
                                  clock=lambda: next(ticks))
        self.assertTrue(search.invoke.called)
        self.assertIn("https://rail.example/service-notice", report)
        self.assertIn("The cause is unconfirmed.", report)
        events = [json.loads(line) for line in event_output.getvalue().splitlines()]
        self.assertEqual([event["event"] for event in events], ["start", "pause", "resume", "finish"])
        self.assertEqual(len({event["run_id"] for event in events}), 1)
        self.assertEqual([event["elapsed_ms"] for event in events], [0, 125, 250, 500])

    def test_run_events_hide_sensitive_text(self):
        from dataclasses import replace
        from src.offline import OfflineRunError, run_offline_case
        from src.offline_cases import CASES

        event_output = io.StringIO()
        case = replace(CASES["train-pause"], topic="private-topic-marker")
        source_excerpt = "private-excerpt-marker"
        key = "private-key-marker"
        search = Mock()
        search.invoke.side_effect = RuntimeError(f"raw error {source_excerpt} {key}")
        with self.assertRaisesRegex(OfflineRunError, "search_failed") as caught:
            run_offline_case(case, event_output=event_output, search=search)
        raw_events = event_output.getvalue()
        for marker in (case.topic, source_excerpt, key, "raw error"):
            self.assertNotIn(marker, raw_events)
            self.assertNotIn(marker, str(caught.exception))
        events = [json.loads(line) for line in raw_events.splitlines()]
        self.assertEqual([event["event"] for event in events], ["start", "pause", "resume", "failure"])
        self.assertEqual(events[-1]["error_label"], "search_failed")
        self.assertEqual(len({event["run_id"] for event in events}), 1)
        allowed = {"run_id", "step", "event", "elapsed_ms", "outcome", "error_label"}
        for event in events:
            self.assertLessEqual(set(event), allowed)
