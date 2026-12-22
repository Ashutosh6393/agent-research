from urllib.parse import urlsplit

from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from agent_research.config import Settings

from .langfuse import LangfuseSink
from .runtime import OFF, Observer


def _export_url(endpoint: str | None, setting: str) -> str:
    endpoint = (endpoint or "").rstrip("/")
    url = urlsplit(endpoint)
    secure = url.scheme == "https" or (url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1", "::1"})
    if not (secure and url.hostname) or url.username or url.password or url.query or url.fragment:
        raise ValueError(f"Set an HTTPS or loopback {setting}")
    return endpoint


def configured_observer(settings: Settings, *, service_name: str = "agent-research") -> Observer:
    if settings.observability_mode == "off":
        return OFF
    if settings.observability_mode == "offline":
        return Observer.offline()

    endpoint = _export_url(settings.otlp_endpoint, "AGENT_RESEARCH_OTLP_ENDPOINT")
    resource = Resource({"service.name": service_name})
    client = None
    public, secret = settings.langfuse_public_key, settings.langfuse_secret_key
    if settings.langfuse_base_url or public or secret:
        base_url = _export_url(settings.langfuse_base_url, "AGENT_RESEARCH_LANGFUSE_BASE_URL")
        if not public or not secret:
            raise ValueError("Set both Langfuse keys to export model metadata")
        from langfuse import Langfuse

        provider = TracerProvider(resource=resource, shutdown_on_exit=False)
        client = Langfuse(base_url=base_url, public_key=public.get_secret_value(), secret_key=secret.get_secret_value(),
                          tracer_provider=provider, timeout=3, debug=False)
    traces = TracerProvider(resource=resource, shutdown_on_exit=False)
    traces.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{endpoint}/v1/traces", timeout=3)))
    reader = PeriodicExportingMetricReader(OTLPMetricExporter(endpoint=f"{endpoint}/v1/metrics", timeout=3),
                                           export_interval_millis=60_000, export_timeout_millis=3_000)
    meters = MeterProvider(resource=resource, metric_readers=[reader], shutdown_on_exit=False)

    def shutdown() -> None:
        try:
            if client is not None:
                client.shutdown()
        finally:
            try:
                meters.shutdown()
            finally:
                traces.shutdown()

    sink = LangfuseSink.from_client(client) if client is not None else None
    return Observer(traces.get_tracer("agent-research"), model_sink=sink, meter_provider=meters, shutdown=shutdown)
