import io
import unittest


class PhaseOneQualityTests(unittest.TestCase):
    def test_all_four_briefs_meet_the_fixed_evidence_rules(self):
        from src.offline import run_offline_case

        reports = {
            name: run_offline_case(name, event_output=io.StringIO())
            for name in ("train-pause", "station-history", "disputed-tunnel", "no-evidence")
        }
        train = reports["train-pause"]
        self.assertIn("Service stopped on May 3", train)
        self.assertIn("Sources checked on May 5", train)
        history = reports["station-history"]
        self.assertLess(history.index("opened in 1912"), history.index("extended in 1931"))
        self.assertIn("Both posts repeat one person's claim", reports["disputed-tunnel"])
        self.assertIn("The claim remains unsupported", reports["disputed-tunnel"])
        self.assertIn("could not verify", reports["no-evidence"])
        self.assertNotIn("https://", reports["no-evidence"])

    def test_score_rejects_wrong_dates_and_links(self):
        from src.offline import run_offline_case
        from src.offline_quality import check_brief

        report = run_offline_case("train-pause", event_output=io.StringIO())
        self.assertEqual(check_brief("train-pause", report), [])
        wrong_date = report.replace("Service stopped on May 3", "Service stopped on May 4")
        missing_source = report.replace("https://rail.example/service-notice", "https://rail.example/made-up")
        swapped_source = report.replace("https://rail.example/service-notice", "https://rail.example/bus-note")
        for brief in (wrong_date, missing_source, swapped_source):
            with self.subTest(brief=brief):
                self.assertTrue(check_brief("train-pause", brief))

    def test_runner_fails_when_report_loses_a_required_fact(self):
        from dataclasses import replace
        from src.offline import OfflineRunError, run_offline_case
        from src.offline_cases import CASES

        case = CASES["train-pause"]
        bad_case = replace(case, brief_body=case.brief_body.replace("May 3", "May 4"))
        events = io.StringIO()
        with self.assertRaisesRegex(OfflineRunError, "brief_checks_failed"):
            run_offline_case(bad_case, event_output=events)
        self.assertIn('"event": "failure"', events.getvalue())
        self.assertNotIn('"event": "finish"', events.getvalue())
