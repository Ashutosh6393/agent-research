from enum import StrEnum
from typing import Literal

Operation = Literal["model", "search", "page", "document"]
ReplyFailureReason = Literal[
    "output_length", "structured_parse", "schema_validation", "model_not_found", "unsupported_parameter",
    "unsupported_value", "invalid_json_schema", "unclassified_request_rejection",
]


class FailureCode(StrEnum):
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "operation_timeout"
    TEMPORARY = "provider_unavailable"
    QUOTA = "quota_exhausted"
    AUTH = "authentication_failed"
    INVALID_REQUEST = "invalid_provider_request"
    REFUSAL = "provider_refusal"
    INVALID_REPLY = "invalid_model_reply"
    NOT_FOUND = "page_not_found"
    BLOCKED = "blocked_destination"
    UNKNOWN = "provider_error"
    CIRCUIT_OPEN = "provider_paused"
    DEADLINE = "run_timeout"
    BUDGET = "model_budget_limit"
    CANCELLED = "run_cancelled"


TRANSIENT = frozenset({FailureCode.RATE_LIMIT, FailureCode.TIMEOUT, FailureCode.TEMPORARY})


class ProviderFailure(Exception):
    def __init__(self, code: FailureCode, *, operation: Operation, provider: str, retry_after: float | None = None,
                 reason: ReplyFailureReason | None = None):
        super().__init__(code.value)
        self.code = code
        self.operation = operation
        self.provider = provider
        self.retry_after = retry_after
        self.reason = reason
