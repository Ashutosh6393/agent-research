from typing import Protocol

from pydantic import BaseModel

from agent_research.research.schemas import ModelUsage


class StructuredClient(Protocol):
    def invoke_structured(self, task: str, schema: type[BaseModel]) -> tuple[object, ModelUsage]: ...


class OpenAIModelProvider:
    def __init__(self, *, client: StructuredClient):
        self.client = client

    def generate_structured[Reply: BaseModel](self, task: str, schema: type[Reply]) -> tuple[Reply, ModelUsage]:
        reply, usage = self.client.invoke_structured(task, schema)
        return schema.model_validate(reply), ModelUsage.model_validate(usage)
