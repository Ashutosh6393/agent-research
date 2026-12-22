def test_real_langfuse_sdk_exports_only_checked_model_metadata():
    from langfuse import Langfuse
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from agent_research.observability.langfuse import LangfuseSink
    from agent_research.observability.runtime import Observer

    exporter = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    client = Langfuse(public_key="pk-local-fixture", secret_key="sk-local-fixture", base_url="http://127.0.0.1:9",
                      tracer_provider=provider, span_exporter=exporter)
    observer = Observer.offline(model_sink=LangfuseSink.from_client(client))
    try:
        with observer.activate(), observer.span("provider.model"):
            link = observer.link()
            observer.model({"provider": "openai", "attempt": 1, "template": "plan/v1", "input_tokens": 7,
                            "prompt": "private prompt fixture", "reply": "private reply fixture",
                            "api_key": "private key fixture"})
        client.flush()
        generations = [span for span in exporter.get_finished_spans() if span.name == "research-model"]
        assert len(generations) == 1
        assert f"{generations[0].context.trace_id:032x}" == link.trace_id
        assert "plan/v1" in repr(generations[0].attributes)
        assert all(marker not in repr(generations[0].attributes) for marker in
                   ("private prompt fixture", "private reply fixture", "private key fixture"))
    finally:
        client.shutdown()
