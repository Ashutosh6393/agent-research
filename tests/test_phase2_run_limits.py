import unittest
from collections import Counter
from unittest.mock import Mock, patch

from langchain.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.types import Command
from langsmith import tracing_context

from src.deep_agent import build_research_graph
from src.utils.objects import Analyst, Perspectives
from src.utils.states import SearchQuery


class ScriptedModel:
    def __init__(self, *, turns=1, repeat=False, report_hook=None):
        self.turns = turns
        self.repeat = repeat
        self.report_hook = report_hook
        self.questions = Counter()
        self.calls = []
        self.prompts = []

    def with_structured_output(self, schema):
        return Mock(invoke=lambda messages: self.structured(schema, messages))

    def structured(self, schema, messages):
        self.calls.append(schema.__name__)
        self.prompts.append((schema.__name__, messages))
        if schema is Perspectives:
            return Perspectives(analysts=[Analyst(
                name=name, affiliation="Sample Newsroom", role="Researcher", description=name,
            ) for name in ("alpha", "beta", "gamma")])
        name = messages[-1].content.split()[0]
        query = f"{name} {self.questions[name]}"
        if self.repeat and name == "alpha":
            query = " Alpha   Pause " if self.questions[name] == 1 else "alpha pause"
        return SearchQuery(search_query=query)

    def invoke(self, messages):
        instructions = messages[0].content
        request = messages[-1].content
        if instructions.startswith("You are an analyst tasked"):
            name = instructions.split("Name: ", 1)[1].splitlines()[0]
            self.questions[name] += 1
            self.calls.append("question")
            closing = " Thank you so much for your help!" if self.questions[name] >= self.turns else ""
            return AIMessage(content=f"{name} asks about the railway.{closing}")
        if instructions.startswith("You are an expert being interviewed"):
            self.calls.append("answer")
            self.prompts.append((request.split()[0], messages))
            return AIMessage(content=f"{request.split()[0]} answer")
        if instructions.startswith("You are an expert technical writer"):
            self.calls.append("section")
            name = instructions.split("focus area of the analyst: ", 1)[1].splitlines()[0].rstrip(".")
            return AIMessage(content=f"{name} section [source](https://rail.example/{name})")
        self.calls.append("report")
        self.prompts.append(("report", messages))
        if self.report_hook:
            self.report_hook()
        return AIMessage(content="Compiled report")


class PhaseTwoRunLimitTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(tracing_context(enabled=False))
        for target in ("dotenv.load_dotenv", "socket.getaddrinfo", "socket.socket.connect", "socket.socket.connect_ex"):
            self.enterContext(patch(target, side_effect=AssertionError(f"Offline: {target}")))

    def start(self, model, search=None, *, analysts=2, **options):
        serde = JsonPlusSerializer(allowed_msgpack_modules=[(Analyst.__module__, Analyst.__name__)])
        graph = build_research_graph(model=model, search=search, **options).compile(
            checkpointer=InMemorySaver(serde=serde),
        )
        config = {"configurable": {"thread_id": self.id()}, "recursion_limit": 100}
        paused = graph.invoke({"topic": "Train service", "max_analysts": analysts}, config)
        return graph, config, paused

    def make_search(self, *, long=False):
        def results(request):
            name = request["query"].strip().split()[0].lower()
            return {"results": [{
                "url": f"https://rail.example/{name}",
                "content": f"{name}-private-excerpt " + ("x" * 9000 if long else "short note"),
            }]}
        return Mock(invoke=Mock(side_effect=results))

    def test_analyst_list_is_capped_before_review(self):
        model = ScriptedModel()
        search = self.make_search()
        graph, config, paused = self.start(model, search, analysts=1)
        names = [analyst["name"] for analyst in paused["__interrupt__"][0].value["analysts"]]
        self.assertEqual(names, ["alpha"])
        graph.invoke(Command(resume="approved"), config)
        self.assertEqual(search.invoke.call_count, 1)

    def test_repeated_query_in_later_turn_stops_only_its_interview(self):
        model = ScriptedModel(turns=2, repeat=True)
        search = self.make_search()
        graph, config, _ = self.start(model, search)
        result = graph.invoke(Command(resume="approved"), config)
        queries = [call.args[0]["query"].strip().split()[0].lower() for call in search.invoke.call_args_list]
        self.assertEqual(Counter(queries), {"alpha": 1, "beta": 2})
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["stop_reason"], "repeated_search")
        self.assertIn("alpha section", result["final_report"])
        self.assertIn("beta section", result["final_report"])

    def test_parallel_interviews_fit_the_same_run_budget(self):
        from src.utils.limits import RunLimits

        model = ScriptedModel()
        search = self.make_search()
        graph, config, _ = self.start(model, search, limits=RunLimits(model_calls=8, search_calls=1))
        result = graph.invoke(Command(resume="approved"), config)
        self.assertEqual(search.invoke.call_count, 1)
        self.assertLessEqual(len(model.calls), 8)
        self.assertEqual(result["run_usage"]["search_calls"], 1)
        self.assertEqual(result["status"], "partial")
        self.assertIn("alpha section", result["final_report"])
        self.assertNotIn("beta section", result["final_report"])

    def test_late_search_result_is_ignored_and_no_next_call_starts(self):
        from src.utils.limits import RunLimits

        now = [0.0]
        model = ScriptedModel()
        search = Mock()

        def finish_late(_request):
            now[0] += 11
            return {"results": [{"url": "https://rail.example/late", "content": "late evidence"}]}

        search.invoke.side_effect = finish_late
        graph, config, _ = self.start(model, search, analysts=1, limits=RunLimits(active_seconds=10), clock=lambda: now[0])
        result = graph.invoke(Command(resume="approved"), config)
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(result["stop_reason"], "deadline")
        self.assertEqual(result["run_usage"]["search_calls"], 1)
        self.assertNotIn("late evidence", result["final_report"])
        self.assertNotIn("answer", model.calls)

    def test_review_wait_does_not_spend_time_and_late_report_keeps_sections(self):
        from src.utils.limits import RunLimits

        now = [0.0]

        def finish_late():
            now[0] += 11

        model = ScriptedModel(report_hook=finish_late)
        graph, config, _ = self.start(model, self.make_search(), analysts=1,
                                      limits=RunLimits(active_seconds=10), clock=lambda: now[0])
        now[0] = 3600
        result = graph.invoke(Command(resume="approved"), config)
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["stop_reason"], "deadline")
        self.assertIn("alpha section [source](https://rail.example/alpha)", result["final_report"])
        self.assertEqual(model.calls.count("report"), 1)

    def test_interview_prompts_are_bounded_and_notes_stay_separate(self):
        from src.utils.limits import RunLimits

        model = ScriptedModel()
        graph, config, _ = self.start(model, self.make_search(long=True), limits=RunLimits(prompt_bytes=3500))
        result = graph.invoke(Command(resume="approved"), config)
        self.assertEqual(result["status"], "complete")
        answer_prompts = {name: "".join(message.content for message in messages)
                          for name, messages in model.prompts if name in {"alpha", "beta"}}
        self.assertEqual(set(answer_prompts), {"alpha", "beta"})
        for name, other in (("alpha", "beta"), ("beta", "alpha")):
            self.assertIn(f"{name}-private-excerpt", answer_prompts[name])
            self.assertNotIn(f"{other}-private-excerpt", answer_prompts[name])
            self.assertLessEqual(len(answer_prompts[name].encode()), 3500)
        report_prompts = ["".join(message.content for message in messages)
                          for name, messages in model.prompts if name == "report"]
        self.assertTrue(report_prompts)
        for prompt in report_prompts:
            self.assertNotIn("private-excerpt", prompt)
            self.assertLess(prompt.index("alpha section"), prompt.index("beta section"))

    def test_revision_limit_stops_before_fourth_plan(self):
        model = ScriptedModel()
        search = self.make_search()
        graph, config, _ = self.start(model, search)
        for _ in range(3):
            result = graph.invoke(Command(resume="Revise the plan"), config)
        self.assertFalse(result.get("__interrupt__"))
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(result["stop_reason"], "revision_limit")
        self.assertEqual(model.calls.count("Perspectives"), 3)
        search.invoke.assert_not_called()

    def test_missing_usage_charges_the_requested_output_allowance(self):
        from src.utils.limits import RunLimits

        model = ScriptedModel()
        graph, config, _ = self.start(model, self.make_search(), limits=RunLimits(output_tokens=64, reply_tokens=64))
        result = graph.invoke(Command(resume="approved"), config)
        self.assertEqual(model.calls, ["Perspectives"])
        self.assertEqual(result["run_usage"]["output_tokens"], 64)
        self.assertEqual(result["stop_reason"], "output_limit")

    def test_empty_analyst_list_stops_without_review(self):
        model = ScriptedModel()
        model.structured = Mock(return_value=Perspectives(analysts=[]))
        _, _, result = self.start(model)
        self.assertFalse(result.get("__interrupt__"))
        self.assertEqual(result["stop_reason"], "no_analysts")

    def test_zero_model_budget_makes_no_calls(self):
        from src.utils.limits import RunLimits

        model = ScriptedModel()
        _, _, result = self.start(model, limits=RunLimits(model_calls=0))
        self.assertEqual(model.calls, [])
        self.assertEqual(result["stop_reason"], "model_limit")

    def test_failed_search_consumes_an_attempt(self):
        model = ScriptedModel()
        search = Mock()
        search.invoke.side_effect = RuntimeError("private search details")
        graph, config, _ = self.start(model, search, analysts=1)
        result = graph.invoke(Command(resume="approved"), config)
        self.assertEqual(result["run_usage"]["search_calls"], 1)
        self.assertEqual(result["stop_reason"], "search_failed")
        self.assertNotIn("private search details", result["final_report"])

    def test_expired_run_stops_before_showing_review(self):
        from src.utils.limits import RunLimits

        ticks = iter((0.0, 0.0, 0.0))
        model = ScriptedModel()
        _, _, result = self.start(model, limits=RunLimits(active_seconds=10),
                                  clock=lambda: next(ticks, 11.0))
        self.assertFalse(result.get("__interrupt__"))
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(result["stop_reason"], "deadline")

    def test_invalid_limit_settings_are_rejected(self):
        from src.utils.limits import RunLimits

        for options, field in (({"reply_tokens": 0}, "reply_tokens"),
                               ({"search_calls": -1}, "search_calls"),
                               ({"active_seconds": float("inf")}, "active_seconds")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                RunLimits(**options)  # pyrefly: ignore [bad-argument-type]
