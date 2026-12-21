import contextlib
import io
import json
import os
import sys
import unittest
from unittest.mock import patch

from main import main


class PhaseFourDemoTests(unittest.TestCase):
    def run_demo(self, *options):
        output, events = io.StringIO(), io.StringIO()
        environment = {key: value for key, value in os.environ.items() if "API_KEY" not in key.upper()}
        environment.update(LANGSMITH_TRACING="true", PORTKEY_API_KEY="private-key-marker")
        with (
            patch.dict(os.environ, environment, clear=True),
            patch.object(sys, "argv", ["main.py", "--offline", "--case", "xai-credit-switch", *options]),
            patch("dotenv.load_dotenv", side_effect=AssertionError("Read .env")),
            patch("socket.getaddrinfo", side_effect=AssertionError("Network lookup")),
            patch("socket.socket.connect", side_effect=AssertionError("Network call")),
            patch("socket.socket.connect_ex", side_effect=AssertionError("Network call")),
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(events),
        ):
            self.assertEqual(main(), 0)
        return output.getvalue(), events.getvalue()

    def test_full_run_switch_keeps_the_search_and_review(self):
        report, raw_events = self.run_demo()
        events = [json.loads(line) for line in raw_events.splitlines()]
        attempts = [event for event in events if event["event"] == "model_attempt"]
        switch_index = next(index for index, event in enumerate(attempts) if event.get("reason") == "xai_credits_exhausted")
        self.assertEqual(attempts[switch_index]["task"], "write_section")
        self.assertEqual(attempts[switch_index + 1]["task"], "write_section")
        self.assertEqual(attempts[switch_index + 1]["provider"], "openai")
        self.assertEqual(attempts[-1]["task"], "review_claims")
        self.assertEqual(attempts[-1]["provider"], "openai")
        self.assertEqual(events[-1]["usage"]["search_calls"], 1)
        self.assertEqual(events[-1]["usage"]["model_calls"], len(attempts))
        self.assertIn("https://rail.example/service-notice", report)
        self.assertNotIn("invented.example", report)

    def test_openai_only_mode_never_calls_xai(self):
        report, raw_events = self.run_demo("--model-route", "openai-only")
        events = [json.loads(line) for line in raw_events.splitlines()]
        attempts = [event for event in events if event["event"] == "model_attempt"]
        self.assertTrue(attempts)
        self.assertEqual({event["provider"] for event in attempts}, {"openai"})
        self.assertFalse(any(event["event"] == "model_switch" for event in events))
        self.assertIn("https://rail.example/service-notice", report)

    def test_local_routing_logs_keep_private_text_out(self):
        _, raw_events = self.run_demo()
        events = [json.loads(line) for line in raw_events.splitlines()]
        changes = [event for event in events if event["event"] == "model_switch"]
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0]["reason"], "xai_credits_exhausted")
        self.assertEqual(len({event["run_id"] for event in events}), 1)
        for marker in ("private-key-marker", "private-provider-error", "Service stopped on May 3.",
                       "https://rail.example", "What does the transit notice"):
            self.assertNotIn(marker, raw_events)
        attempts = [event for event in events if event["event"] == "model_attempt"]
        self.assertTrue(all(event["cost"] is None for event in attempts))
        self.assertTrue(all(event["usage"]["model_calls"] == 1 for event in attempts))
