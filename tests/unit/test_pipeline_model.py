import pytest
from pydantic import ValidationError


def test_openai_adapter_rejects_query_with_unknown_subquestion():
    from agent_research.llm.openai import OpenAIModelProvider
    from agent_research.research.schemas import ModelUsage, ResearchPlan

    class FakeClient:
        calls = 0

        def invoke_structured(self, task, schema):
            self.calls += 1
            assert task == "Plan a rail notice check"
            assert schema is ResearchPlan
            return {
                "objective": "Check the rail notice",
                "sub_questions": [{"id": "q1", "question": "When did service stop?"}],
                "search_queries": [{"subquestion_id": "q2", "query": "rail service notice"}],
            }, ModelUsage(provider="openai", model="fixed", attempt=1)

    client = FakeClient()
    with pytest.raises(ValidationError, match="Each query must point to a subquestion in the plan"):
        OpenAIModelProvider(client=client).generate_structured("Plan a rail notice check", ResearchPlan)
    assert client.calls == 1


def test_openai_factory_sends_limits_and_keeps_unknown_usage():
    from pydantic import SecretStr

    from agent_research.llm.openai import create_openai_provider
    from agent_research.research.schemas import ResearchPlan

    class FakeModel:
        def __init__(self, **options):
            assert options["model"] == "offline-fixture"
            assert options["timeout"] == 4
            assert options["max_retries"] == 0 and options["max_tokens"] == 100

        def with_structured_output(self, schema, *, include_raw, method):
            assert include_raw and method == "function_calling"
            assert schema is ResearchPlan
            return self

        def invoke(self, task):
            assert task == "Check the rail notice"
            return {"raw": object(), "parsing_error": None, "parsed": {
                "objective": "Check the rail notice",
                "sub_questions": [{"id": "q1", "question": "When did service stop?"}],
                "search_queries": [{"subquestion_id": "q1", "query": "rail service notice"}],
            }}

    provider = create_openai_provider(model_id="offline-fixture", api_key=SecretStr(""), model_factory=FakeModel)
    plan, usage = provider.generate_limited("Check the rail notice", ResearchPlan, timeout_seconds=4, output_tokens=100)
    assert plan.search_queries[0].subquestion_id == "q1"
    assert usage.input_tokens is usage.output_tokens is usage.cost_usd is None
