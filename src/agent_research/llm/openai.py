import logging
from collections.abc import Callable
from decimal import Decimal
from typing import Any, Protocol

from openai import APIConnectionError, APIStatusError, APITimeoutError
from pydantic import BaseModel, SecretStr, ValidationError

from agent_research.guardrails.text import model_messages
from agent_research.reliability.errors import FailureCode, ProviderFailure, ReplyFailureReason
from agent_research.research.schemas import ModelUsage

from .prices import model_cost

logger = logging.getLogger(__name__)
REQUEST_REJECTION_REASONS: dict[str, ReplyFailureReason] = {
    "model_not_found": "model_not_found",
    "invalid_model": "model_not_found",
    "unsupported_parameter": "unsupported_parameter",
    "unsupported_value": "unsupported_value",
    "invalid_json_schema": "invalid_json_schema",
}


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
                 estimate_cost: Callable[[str, int], Decimal | None] | None, *,
                 base_url: str | None = None, provider: str = "openai", use_completion_limit: bool = False):
        self.model_id = model_id
        self.api_key = api_key
        self._factory = model_factory
        self._estimate = estimate_cost
        self._base_url = base_url
        self._provider = provider
        self._use_completion_limit = use_completion_limit

    def estimate_cost(self, task: str, output_tokens: int) -> Decimal | None:
        return self._estimate(task, output_tokens) if self._estimate else None

    def generate_structured[Reply: BaseModel](self, task: str, schema: type[Reply]) -> tuple[Reply, ModelUsage]:
        return self.generate_limited(task, schema, timeout_seconds=30, output_tokens=1200)

    def generate_limited[Reply: BaseModel](self, task: str, schema: type[Reply], *,
                                            timeout_seconds: float, output_tokens: int) -> tuple[Reply, ModelUsage]:
        endpoint = {"base_url": self._base_url} if self._base_url is not None else {}
        limit = {"max_completion_tokens" if self._use_completion_limit else "max_tokens": output_tokens}
        model = self._factory(model=self.model_id, api_key=self.api_key, timeout=timeout_seconds,
                              max_retries=0, **limit, **endpoint)
        try:
            result = model.with_structured_output(schema, include_raw=True, method="function_calling").invoke(
                model_messages(task),
            )
        except APITimeoutError:
            raise ProviderFailure(FailureCode.TIMEOUT, operation="model", provider=self._provider) from None
        except APIConnectionError:
            raise ProviderFailure(FailureCode.TEMPORARY, operation="model", provider=self._provider) from None
        except APIStatusError as error:
            raise _status_failure(error, self._provider) from None
        raw = result.get("raw")
        if (getattr(raw, "additional_kwargs", None) or {}).get("refusal"):
            raise ProviderFailure(FailureCode.REFUSAL, operation="model", provider=self._provider)
        if (parsing_error := result.get("parsing_error")) is not None:
            finish_reason = (getattr(raw, "response_metadata", None) or {}).get("finish_reason")
            reason: ReplyFailureReason = "structured_parse"
            if finish_reason == "length":
                reason = "output_length"
            elif isinstance(parsing_error, ValidationError):
                reason = "schema_validation"
            logger.info("invalid_structured_reply schema=%s reason=%s", schema.__name__, reason)
            raise ProviderFailure(FailureCode.INVALID_REPLY, operation="model", provider=self._provider, reason=reason)
        try:
            reply = schema.model_validate(result.get("parsed"))
        except ValidationError:
            logger.info("invalid_structured_reply schema=%s reason=schema_validation", schema.__name__)
            raise ProviderFailure(FailureCode.INVALID_REPLY, operation="model", provider=self._provider,
                                  reason="schema_validation") from None
        raw_usage = getattr(raw, "usage_metadata", None) or {}
        sent, received = raw_usage.get("input_tokens"), raw_usage.get("output_tokens")
        cached = (raw_usage.get("input_token_details") or {}).get("cache_read")
        return reply, ModelUsage(provider=self._provider, model=self.model_id, attempt=1,
                                 input_tokens=sent, output_tokens=received,
                                 cost_usd=model_cost(self.model_id, sent, received, cached))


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


def _status_failure(error: APIStatusError, provider: str) -> ProviderFailure:
    status = error.status_code
    reason: ReplyFailureReason | None = None
    if error.code in {"content_policy_violation", "safety_violations"}:
        code = FailureCode.REFUSAL
    elif status in {401, 403}:
        code = FailureCode.AUTH
    elif status == 429:
        code = FailureCode.QUOTA if error.code in {"insufficient_quota", "billing_hard_limit_reached"} else FailureCode.RATE_LIMIT
    elif status == 408:
        code = FailureCode.TIMEOUT
    elif 500 <= status < 600:
        code = FailureCode.TEMPORARY
    elif 400 <= status < 500:
        code = FailureCode.INVALID_REQUEST
        reason = REQUEST_REJECTION_REASONS.get(error.code or "", "unclassified_request_rejection")
    else:
        code = FailureCode.UNKNOWN
    try:
        retry_after = float(error.response.headers["retry-after"])
    except (KeyError, ValueError):
        retry_after = None
    return ProviderFailure(code, operation="model", provider=provider, retry_after=retry_after, reason=reason)
