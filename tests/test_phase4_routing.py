import unittest
from unittest.mock import Mock, patch

from langchain.messages import HumanMessage, SystemMessage
from langsmith import tracing_context

from src.utils.limits import Budget, RunLimits, empty_usage, message_bytes
from src.utils.nodes import model_reply
from src.utils.states import SearchQuery


class PhaseFourRoutingTests(unittest.TestCase):
    def test_xai_credit_exhaustion_retries_same_request_once_with_openai(self):
        clock = [0.0]
        attempts = []

        class FakePortkey:
            allow_openai = True

            def invoke_route(self, provider, messages, *, schema, timeout, max_tokens):
                attempts.append((provider, tuple(message.content for message in messages), schema, timeout, max_tokens))
                if provider == "xai":
                    clock[0] = 2.0
                    return {"provider": "xai", "error": "credits_exhausted"}
                return {"provider": "openai", "output": SearchQuery(search_query="rail service pause")}

            def with_structured_output(self, schema):
                # Exercise the current model entry point before it knows about routes.
                def invoke(messages):
                    result = self.invoke_route("xai", messages, schema=schema, timeout=5, max_tokens=64)
                    if result.get("error"):
                        raise RuntimeError("Fake xAI credit error")
                    return result["output"]

                return Mock(invoke=invoke)

        limits = RunLimits(model_calls=2, reply_tokens=64, output_tokens=128, call_seconds=5)
        budget = Budget({"capacity": limits.capacity(), "used": empty_usage(), "deadline": 10.0},
                        limits, lambda: clock[0])
        messages = [SystemMessage(content="Write a search query."), HumanMessage(content="Check the rail pause.")]

        with (
            tracing_context(enabled=False),
            patch("dotenv.load_dotenv", side_effect=AssertionError("Read .env")),
            patch("socket.getaddrinfo", side_effect=AssertionError("Network lookup")),
            patch("socket.socket.connect", side_effect=AssertionError("Network call")),
            patch("socket.socket.connect_ex", side_effect=AssertionError("Network call")),
        ):
            result = model_reply(messages, model=FakePortkey(), budget=budget, schema=SearchQuery)

        self.assertEqual(result, SearchQuery(search_query="rail service pause"))
        prompt = tuple(message.content for message in messages)
        self.assertEqual(attempts, [("xai", prompt, SearchQuery, 5, 64), ("openai", prompt, SearchQuery, 3, 64)])
        self.assertEqual(budget.state["used"]["model_calls"], 2)
        self.assertEqual(budget.state["used"]["prompt_bytes"], 2 * sum(map(message_bytes, messages)))
        self.assertEqual(budget.state["used"]["output_tokens"], 128)

    def test_confirmed_switch_sticks_to_this_run(self):
        class FakeGateway:
            allow_openai = True

            def __init__(self):
                self.calls = []

            def invoke_route(self, provider, messages, *, schema, timeout, max_tokens):
                self.calls.append(provider)
                if provider == "xai":
                    return {"provider": provider, "error": "credits_exhausted"}
                return {"provider": provider, "output": "success"}

        limits = RunLimits()
        state = {"capacity": limits.capacity(), "used": empty_usage(), "deadline": 10.0}
        gateway = FakeGateway()
        prompt = [HumanMessage(content="Offline example")]
        first = Budget(state, limits, lambda: 0.0)
        model_reply(prompt, model=gateway, budget=first)
        model_reply(prompt, model=gateway, budget=Budget(first.state, limits, lambda: 0.0))
        model_reply(prompt, model=gateway, budget=Budget(state, limits, lambda: 0.0))
        self.assertEqual(gateway.calls, ["xai", "openai", "openai", "xai", "openai"])
