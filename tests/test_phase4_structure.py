import os
import unittest
from unittest.mock import patch

from pydantic import ValidationError


class PhaseFourStructureTests(unittest.TestCase):
    def test_settings_load_env_and_mask_secrets(self):
        from src.config import Settings

        with patch.dict(os.environ, {
            "XAI_API_KEY": "fake-value-for-test",
            "XAI_MODEL": "test-model",
            "TAVILY_MAX_RESULTS": "4",
            "OPENAI_API_KEY": "",
        }, clear=True):
            settings = Settings(_env_file=None)

        self.assertEqual(settings.xai_model, "test-model")
        self.assertEqual(settings.tavily_max_results, 4)
        self.assertEqual(settings.xai_api_key.get_secret_value(), "fake-value-for-test")  # pyrefly: ignore [missing-attribute]
        self.assertNotIn("fake-value-for-test", repr(settings))
        self.assertIsNone(settings.openai_api_key)

    def test_settings_reject_invalid_values(self):
        from src.config import Settings

        with patch.dict(os.environ, {"TAVILY_MAX_RESULTS": "0"}, clear=True):
            with self.assertRaises(ValidationError):
                Settings(_env_file=None)

    def test_model_reply_schemas_reject_invalid_fields(self):
        from src.schemas.replies import ClaimReply, VerdictReply

        with self.assertRaises(ValidationError):
            ClaimReply.model_validate({"text": "   ", "evidence": []})
        with self.assertRaises(ValidationError):
            VerdictReply.model_validate({"claim_id": "C1", "evidence_id": "E1", "verdict": "certain"})
        claim = ClaimReply.model_validate({"text": "Service stopped.", "evidence": []})
        self.assertEqual(claim.text, "Service stopped.")

    def test_gateway_section_requests_a_pydantic_schema(self):
        from src.schemas.replies import ClaimBatch
        from src.utils.limits import Budget, RunLimits, empty_usage
        from src.utils.nodes import write_section
        from src.utils.objects import Analyst

        class FakeGateway:
            allow_openai = False

            def invoke_route(self, provider, messages, *, schema, timeout, max_tokens):
                self.schema = schema
                return {"provider": provider, "output": {"claims": [{"text": "Service stopped."}]}}

        gateway = FakeGateway()
        limits = RunLimits()
        budget = Budget({"capacity": limits.capacity(), "deadline": 10, "used": empty_usage()}, limits, lambda: 0)
        section = write_section({"analyst": Analyst(name="Sample", affiliation="News", role="Analyst",  # pyrefly: ignore [bad-typed-dict-key]
                                                   description="Rail"), "context": []}, model=gateway, budget=budget)
        self.assertIs(gateway.schema, ClaimBatch)
        self.assertIn("Service stopped.", section["sections"][0])
