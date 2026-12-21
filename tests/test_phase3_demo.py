import contextlib
import io
import os
import sys
import unittest
from unittest.mock import patch

from main import main


class PhaseThreeDemoTests(unittest.TestCase):
    def test_offline_evidence_and_conflict_cases(self):
        environment = {key: value for key, value in os.environ.items() if "API_KEY" not in key.upper()}
        environment["LANGSMITH_TRACING"] = "true"
        with (
            patch.dict(os.environ, environment, clear=True),
            patch("dotenv.load_dotenv", side_effect=AssertionError("Read .env")),
            patch("socket.getaddrinfo", side_effect=AssertionError("Network lookup")),
            patch("socket.socket.connect", side_effect=AssertionError("Network call")),
            patch("socket.socket.connect_ex", side_effect=AssertionError("Network call")),
        ):
            reports = {}
            for case in ("evidence-checks", "disputed-evidence"):
                with self.subTest(case=case):
                    output = io.StringIO()
                    with (
                        patch.object(sys, "argv", ["main.py", "--offline", "--case", case]),
                        contextlib.redirect_stdout(output),
                        contextlib.redirect_stderr(io.StringIO()),
                    ):
                        self.assertEqual(main(), 0)
                    reports[case] = output.getvalue()
        checked = reports["evidence-checks"]
        self.assertEqual(checked.count("https://rail.example/service-notice"), 1)
        self.assertNotIn("invented.example", checked)
        self.assertIn("An electrical fault caused the pause", checked.split("## What to check before filming", 1)[1])
        disputed = reports["disputed-evidence"].split("## Disputed", 1)[1]
        self.assertIn("https://rail.example/service-notice", disputed)
        self.assertIn("https://operator.example/update", disputed)
        self.assertIn("May 4", disputed)
