import os
import unittest
from unittest.mock import Mock, patch


class PhaseOneValidationTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "XAI_API_KEY": "offline-placeholder",
            "TAVILY_API_KEY": "offline-placeholder",
        }))
        self.enterContext(patch("dotenv.load_dotenv", return_value=False))
        from src.utils.nodes import create_analysts

        self.create_analysts = create_analysts
        self.model = self.enterContext(patch("src.utils.nodes.llm", Mock()))
        self.model.return_value = self.model
        self.model.with_structured_output.return_value.invoke.return_value = {
            "analysts": []
        }

    def test_invalid_analyst_counts_stop_before_model_call(self):
        for count in (0, 6, True, False, "2", 2.5):
            with self.subTest(count=count):
                with self.assertRaisesRegex(ValueError, "max_analysts"):
                    self.create_analysts({"topic": "Station history", "max_analysts": count})
        with self.assertRaisesRegex(ValueError, "max_analysts"):
            self.create_analysts({"topic": "Station history"})
        self.assertEqual(self.model.mock_calls, [])

    def test_missing_non_text_and_oversized_topics_stop_before_model_call(self):
        for state in (
            {"max_analysts": 1},
            {"topic": 12, "max_analysts": 1},
            {"topic": "a" * 501, "max_analysts": 1},
        ):
            with self.subTest(state=state):
                with self.assertRaisesRegex(ValueError, "topic"):
                    self.create_analysts(state)
        self.assertEqual(self.model.mock_calls, [])

    def test_valid_bounds_and_trimmed_topic(self):
        for count in (1, 5):
            with self.subTest(count=count):
                topic = "a" * 500
                result = self.create_analysts({"topic": f"  {topic}  ", "max_analysts": count})
                self.assertEqual(result["topic"], topic)
                messages = self.model.with_structured_output.return_value.invoke.call_args.args[0]
                self.assertIn(f"topic:\n{topic}\n", messages[0].content)
