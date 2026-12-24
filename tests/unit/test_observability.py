from decimal import Decimal


def test_model_record_omits_prompt_output_and_credentials():
    from agent_research.observability.events import ModelRecorder

    records = []
    recorder = ModelRecorder(records.append)
    recorder.record({
        "provider": "openai", "attempt": 1, "input_tokens": 12, "output_tokens": 5,
        "cost_usd": Decimal("0.0125"), "prompt": "private prompt fixture",
        "reply": "private reply fixture", "Authorization": "private header fixture",
        "api_key": "private key fixture",
    })
    assert len(records) == 1
    assert records[0].model_dump(exclude_none=True) == {
        "provider": "openai", "attempt": 1, "input_tokens": 12, "output_tokens": 5,
        "cost_usd": Decimal("0.0125"),
    }


def test_offline_open_telemetry_records_parent_and_stage():
    import pytest

    pytest.importorskip("opentelemetry.sdk")
    from agent_research.observability.runtime import Observer

    observer = Observer.offline()
    with observer.span("research.worker"):
        with observer.span("research.plan", outcome="completed", prompt="fixture private text"):
            pass
    planner, worker = observer.spans()
    assert planner.name == "research.plan"
    assert planner.parent.span_id == worker.context.span_id
    assert planner.attributes == {"outcome": "completed"}
    assert planner.end_time >= planner.start_time
    assert Observer().spans() == []


def test_langfuse_adapter_emits_only_checked_generation_fields(caplog):
    from agent_research.observability.events import ModelRecorder
    from agent_research.observability.langfuse import LangfuseSink

    calls = []
    recorder = ModelRecorder(LangfuseSink(calls.append))
    recorder.record({"provider": "openai", "attempt": 1, "template": "plan/v1",
                     "input_tokens": 7, "cost_usd": "0.012", "reply": "private fixture"})
    assert len(calls) == 1
    assert calls[0]["metadata"]["template"] == "plan/v1"
    assert calls[0]["usage_details"] == {"input": 7}
    assert "private fixture" not in repr(calls)

    def broken(_record):
        raise ConnectionError("private collector error")

    ModelRecorder(LangfuseSink(broken)).record({"provider": "openai", "attempt": 1})
    assert "model_observation_sink_failed" in caplog.text
    assert "private collector error" not in caplog.text


def test_decision_records_accept_only_listed_values():
    from agent_research.observability.runtime import Observer

    observer = Observer.offline()
    with observer.span("research.decision", decision="approve", draft_version=2, waited_seconds=604_800,
                       notes="private note", recipient="private@example.com", route_choice="direct"):
        pass
    with observer.span("research.decision", decision="private note", draft_version="private", waited_seconds=-1,
                       route_choice="private answer"):
        pass
    listed, other = observer.spans()
    assert listed.attributes == {"decision": "approve", "draft_version": 2, "waited_seconds": 604_800,
                                 "route_choice": "direct"}
    assert other.attributes == {}
