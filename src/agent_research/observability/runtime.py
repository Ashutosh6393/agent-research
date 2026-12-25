import logging
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal
from typing import Any
from uuid import UUID

from opentelemetry.context import Context
from opentelemetry.trace import NonRecordingSpan, Span, SpanContext, StatusCode, TraceFlags, get_current_span
from opentelemetry.trace import set_span_in_context
from pydantic import BaseModel, Field, ValidationError

from .events import ModelRecord, ModelRecorder

logger = logging.getLogger(__name__)

SPAN_NAMES = frozenset({
    "api.request", "research.submit", "research.worker", "research.run", "research.plan", "research.act", "research.search",
    "research.extract", "research.assess", "research.synthesize", "research.verify", "research.output",
    "db.claim", "db.submit", "db.checkpoint.read", "db.checkpoint.write", "db.finish",
    "research.pause", "research.decision", "research.delivery", "question.route",
    "provider.search", "provider.page", "provider.document", "provider.model", "provider.model.route",
})
OUTCOMES = frozenset({"completed", "partial", "failed", "timed_out", "canceled", "interrupted", "replayed",
                      "awaiting_approval", "sent", "held"})
DECISIONS = frozenset({"approve", "request_edits", "reject", "cancel", "expire"})
QUESTION_ROUTES = frozenset({"direct", "research", "declined", "budget_too_low"})
PROVIDERS = frozenset({"openai", "xai", "primary", "backup", "fixture", "other"})
ROUTES = frozenset({
    "/api/v1/me", "/api/v1/admin/overview",
    "/api/v1/research", "/api/v1/research/{job_id}", "/api/v1/research/{job_id}/report",
    "/api/v1/research/{job_id}/cancel", "/api/v1/research/{job_id}/draft", "/api/v1/research/{job_id}/review",
    "/api/v1/questions", "/health/live", "/health/ready", "other",
})


class TraceLink(BaseModel):
    trace_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    span_id: str = Field(pattern=r"^[a-f0-9]{16}$")
    sampled: bool

    def context(self) -> Context:
        return set_span_in_context(NonRecordingSpan(SpanContext(
            trace_id=int(self.trace_id, 16), span_id=int(self.span_id, 16), is_remote=True,
            trace_flags=TraceFlags(1 if self.sampled else 0),
        )), Context())


def _attributes(values: dict[str, object]) -> dict[str, str | int | bool]:
    safe: dict[str, str | int | bool] = {}
    for key, value in values.items():
        if key in {"job_id", "execution_id"} and isinstance(value, (str, UUID)):
            try:
                safe[key] = str(UUID(str(value)))
            except ValueError:
                continue
        elif key in {"claim", "status_code", "attempt", "rounds", "draft_version"} and type(value) is int and 0 <= value <= 100_000:
            safe[key] = value
        elif key == "waited_seconds" and type(value) is int and 0 <= value <= 1_000_000:
            safe[key] = value
        elif key in {"resumed", "fallback", "retry"} and isinstance(value, bool):
            safe[key] = value
        elif isinstance(value, str):
            allowed = {
                "outcome": OUTCOMES, "decision": DECISIONS, "route_choice": QUESTION_ROUTES, "provider": PROVIDERS, "route": ROUTES,
                "method": {"GET", "POST", "HEAD"}, "operation": {"load", "save", "search", "page", "model"},
            }.get(key, ())
            if value in allowed:
                safe[key] = value
    return safe


def _record_failed() -> None:
    # The error text can hold private collector details.
    logger.warning("trace_record_failed")


@dataclass
class SafeSpan:
    span: Span | None = None

    def set(self, **attributes: object) -> None:
        if self.span is not None:
            try:
                self.span.set_attributes(_attributes(attributes))
            except Exception:
                _record_failed()

    def failed(self) -> None:
        self.set(outcome="failed")
        if self.span is not None:
            try:
                self.span.set_status(StatusCode.ERROR)
            except Exception:
                _record_failed()


active_observer: ContextVar["Observer | None"] = ContextVar("active_observer", default=None)


class Observer:
    def __init__(self, tracer=None, exporter=None, *, model_sink: Callable[[ModelRecord], None] | None = None,
                 meter_provider=None, metric_reader=None, shutdown: Callable[[], None] | None = None):
        self.tracer = tracer
        self.exporter = exporter
        self.model_sink = model_sink
        self.meter_provider, self.metric_reader = meter_provider, metric_reader
        self.metrics_registered = False
        self._shutdown = shutdown

    @classmethod
    def offline(cls, *, model_sink: Callable[[ModelRecord], None] | None = None) -> "Observer":
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import InMemoryMetricReader
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

        exporter = InMemorySpanExporter()
        provider = TracerProvider(shutdown_on_exit=False)
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        reader = InMemoryMetricReader()
        meters = MeterProvider(metric_readers=[reader], shutdown_on_exit=False)
        return cls(provider.get_tracer("agent-research"), exporter, model_sink=model_sink,
                   meter_provider=meters, metric_reader=reader)

    @contextmanager
    def activate(self) -> Iterator[None]:
        current = active_observer.set(self)
        try:
            yield
        finally:
            active_observer.reset(current)

    @contextmanager
    def span(self, name: str, *, root: bool = False, parent: TraceLink | None = None,
             **attributes: object) -> Iterator[SafeSpan]:
        if self.tracer is None or name not in SPAN_NAMES:
            yield SafeSpan()
            return
        context = parent.context() if parent else Context() if root else None
        # Tracing problems must never reach the work being traced.
        try:
            manager = self.tracer.start_as_current_span(name, context=context, record_exception=False,
                                                        set_status_on_exception=False)
            safe = SafeSpan(manager.__enter__())
        except Exception:
            _record_failed()
            yield SafeSpan()
            return
        safe.set(**attributes)
        try:
            yield safe
        except BaseException as error:
            if isinstance(error, Exception):
                safe.failed()
            self._end(manager, error)
            raise
        self._end(manager)

    @staticmethod
    def _end(manager: Any, error: BaseException | None = None) -> None:
        try:
            manager.__exit__(type(error) if error else None, error, error.__traceback__ if error else None)
        except Exception as problem:
            if problem is not error:
                _record_failed()

    def count_question(self, route: str, costs: Sequence[Decimal | None] = ()) -> None:
        """Count a routed question. Costs belong here only when no job holds them."""
        if self.meter_provider is None or route not in QUESTION_ROUTES:
            return
        known = [cost for cost in costs if cost is not None]
        try:
            meter, labels = self.meter_provider.get_meter("agent-research"), {"route": route}
            meter.create_counter("agent_research.questions").add(1, labels)
            if known:
                meter.create_counter("agent_research.question_cost_usd").add(float(sum(known)), labels)
            if len(known) < len(costs):
                meter.create_counter("agent_research.question_unknown_costs").add(len(costs) - len(known), labels)
        except Exception:
            _record_failed()

    def link(self) -> TraceLink | None:
        if self.tracer is None:
            return None
        span = get_current_span().get_span_context()
        if not span.is_valid:
            return None
        return TraceLink(trace_id=f"{span.trace_id:032x}", span_id=f"{span.span_id:016x}",
                         sampled=span.trace_flags.sampled)

    @staticmethod
    def restore_link(data: object) -> TraceLink | None:
        if data is None:
            return None
        try:
            link = TraceLink.model_validate(data)
        except ValidationError:
            return None
        if not int(link.trace_id, 16) or not int(link.span_id, 16):
            return None
        return link

    def spans(self) -> list[Any]:
        return list(self.exporter.get_finished_spans()) if self.exporter is not None else []

    def close(self) -> None:
        if self._shutdown is not None:
            self._shutdown()

    def model(self, values: dict[str, object], *, allowed_model: str | None = None) -> None:
        if self.model_sink is not None:
            ModelRecorder(self.model_sink, allowed_models=frozenset([allowed_model] if allowed_model else [])).record(values)


OFF = Observer()


def observer() -> Observer:
    return active_observer.get() or OFF
