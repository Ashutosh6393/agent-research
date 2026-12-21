from collections.abc import Callable
from decimal import Decimal
from typing import Any, Protocol

from pydantic import BaseModel, SecretStr

from agent_research.research.schemas import ModelUsage


class StructuredClient(Protocol):
    def invoke_structured(self, task: str, schema: type[BaseModel]) -> tuple[object, ModelUsage]: ...


class OpenAIModelProvider:
    def __init__(self, *, client: StructuredClient):
        self.client = client

    def generate_structured[Reply: BaseModel](self, task: str, schema: type[Reply]) -> tuple[Reply, ModelUsage]:
        reply, usage = self.client.invoke_structured(task, schema)
        return schema.model_validate(reply), ModelUsage.model_validate(usage)


class ConfiguredOpenAIProvider:
    def __init__(self, model_id: str, api_key: SecretStr, model_factory: Callable[..., Any],
                 estimate_cost: Callable[[str, int], Decimal | None] | None):
        self.model_id = model_id
        self.api_key = api_key
        self._factory = model_factory
        self._estimate = estimate_cost

    def estimate_cost(self, task: str, output_tokens: int) -> Decimal | None:
        return self._estimate(task, output_tokens) if self._estimate else None

    def generate_structured[Reply: BaseModel](self, task: str, schema: type[Reply]) -> tuple[Reply, ModelUsage]:
        return self.generate_limited(task, schema, timeout_seconds=30, output_tokens=1200)

    def generate_limited[Reply: BaseModel](self, task: str, schema: type[Reply], *,
                                            timeout_seconds: float, output_tokens: int) -> tuple[Reply, ModelUsage]:
        model = self._factory(model=self.model_id, api_key=self.api_key, timeout=timeout_seconds,
                              max_retries=0, max_tokens=output_tokens)
        result = model.with_structured_output(schema, include_raw=True, method="function_calling").invoke(task)
        if result.get("parsing_error") is not None:
            error = result["parsing_error"]
            if isinstance(error, Exception):
                raise error
            raise ValueError("Invalid model reply")
        reply = schema.model_validate(result.get("parsed"))
        raw_usage = getattr(result.get("raw"), "usage_metadata", None) or {}
        return reply, ModelUsage(provider="openai", model=self.model_id, attempt=1,
                                 input_tokens=raw_usage.get("input_tokens"),
                                 output_tokens=raw_usage.get("output_tokens"))


def create_openai_provider(*, model_id: str, api_key: SecretStr, model_factory: Callable[..., Any] | None = None,
                           estimate_cost: Callable[[str, int], Decimal | None] | None = None) -> ConfiguredOpenAIProvider:
    if not model_id.strip():
        raise ValueError("Select an approved OpenAI model")
    if model_factory is None:
        if not api_key.get_secret_value():
            raise ValueError("OpenAI credentials are required for live use")
        from langchain_openai import ChatOpenAI

        model_factory = ChatOpenAI
    return ConfiguredOpenAIProvider(model_id, api_key, model_factory, estimate_cost)
