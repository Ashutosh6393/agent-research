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
