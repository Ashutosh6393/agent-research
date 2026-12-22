from collections.abc import Callable
from typing import Any

from .events import ModelRecord
from .runtime import observer


class LangfuseSink:
    """Map a checked generation event to the Langfuse client boundary."""

    def __init__(self, send: Callable[[dict[str, Any]], object]):
        self.send = send

    def __call__(self, record: ModelRecord) -> None:
        metadata = record.model_dump(exclude_none=True, include={"provider", "attempt", "template", "outcome",
                                                                "duration_ms"})
        payload: dict[str, Any] = {"name": "research-model", "as_type": "generation", "metadata": metadata}
        if record.model is not None:
            payload["model"] = record.model
        usage = {name: count for name, count in (("input", record.input_tokens), ("output", record.output_tokens))
                 if count is not None}
        if usage:
            payload["usage_details"] = usage
        if record.cost_usd is not None:
            payload["cost_details"] = {"total": float(record.cost_usd)}
        link = observer().link()
        if link is not None:
            payload["trace_context"] = {"trace_id": link.trace_id, "parent_span_id": link.span_id}
        self.send(payload)

    @classmethod
    def from_client(cls, client) -> "LangfuseSink":
        def send(payload: dict[str, Any]) -> None:
            generation = client.start_observation(**payload)
            generation.end()

        return cls(send)
