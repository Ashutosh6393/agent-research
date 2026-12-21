import unittest
from unittest.mock import Mock, patch

from langchain.messages import HumanMessage
from langsmith import tracing_context

from src.utils.limits import Budget, LimitReached, RunLimits, empty_usage
from src.utils.nodes import model_reply
from src.utils.states import SearchQuery


class ScriptedGateway:
    allow_openai = True

    def __init__(self, *replies):
        self.invoke_route = Mock(side_effect=replies)


class PhaseFourGuardTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(tracing_context(enabled=False))
        for target in ("dotenv.load_dotenv", "socket.getaddrinfo", "socket.socket.connect", "socket.socket.connect_ex"):
            self.enterContext(patch(target, side_effect=AssertionError("Offline")))

    def call(self, gateway, reason, *, limits=RunLimits()):
        budget = Budget({"used": empty_usage(), "capacity": limits.capacity(), "deadline": 10}, limits, lambda: 0)
        with self.assertRaisesRegex(LimitReached, f"^{reason}$"):
            model_reply([HumanMessage(content="A fixed request")], model=gateway, budget=budget, schema=SearchQuery)
        self.assertEqual(budget.state["used"]["model_calls"], gateway.invoke_route.call_count)
        return [call.args[0] for call in gateway.invoke_route.call_args_list]

    def test_ambiguous_or_denied_errors_do_not_switch(self):
        for error, reason in ((403, "model_failed"), (429, "model_failed"),
                              ("invalid_api_key", "model_auth_failed"), ("access_denied", "model_access_denied"),
                              ("invalid_request", "model_invalid_request"), ("safety_denied", "model_safety_denied"),
                              ("billing_unclear", "xai_billing_unclear")):
            with self.subTest(error=error):
                gateway = ScriptedGateway({"provider": "xai", "error": error})
                self.assertEqual(self.call(gateway, reason), ["xai"])

    def test_backup_uses_remaining_call_prompt_and_output_allowances(self):
        for limits, reason in ((RunLimits(model_calls=1), "model_limit"),
                               (RunLimits(total_prompt_bytes=15), "prompt_limit"),
                               (RunLimits(output_tokens=500), "output_limit")):
            with self.subTest(reason=reason):
                gateway = ScriptedGateway({"provider": "xai", "error": "credits_exhausted"})
                self.assertEqual(self.call(gateway, reason, limits=limits), ["xai"])

    def test_bad_backup_output_and_backup_failure_stop_without_loop(self):
        for reply, reason in (({"provider": "openai", "output": {"unexpected": "field"}}, "model_output_invalid"),
                              ({"provider": "openai", "error": "temporary_issue"}, "openai_backup_failed")):
            with self.subTest(reason=reason):
                gateway = ScriptedGateway({"provider": "xai", "error": "credits_exhausted"}, reply)
                self.assertEqual(self.call(gateway, reason), ["xai", "openai"])
