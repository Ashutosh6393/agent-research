from datetime import datetime, timezone
from decimal import Decimal
from typing import Annotated

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints


def to_utc(value: datetime) -> datetime:
    return value.astimezone(timezone.utc)


class ResearchData(BaseModel):
    model_config = ConfigDict(extra="forbid", revalidate_instances="always")


NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Timestamp = Annotated[AwareDatetime, AfterValidator(to_utc)]
Money = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]
Count = Annotated[int, Field(ge=0, strict=True)]
Score = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
