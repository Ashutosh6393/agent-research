from datetime import datetime, timezone
from decimal import Decimal
from typing import Annotated

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, ValidationError


def to_utc(value: datetime) -> datetime:
    return value.astimezone(timezone.utc)


class ResearchData(BaseModel):
    model_config = ConfigDict(extra="forbid", revalidate_instances="always")


def retain_valid_model_rows[Row: BaseModel](value: object, row_type: type[Row]) -> object:
    if not isinstance(value, list):
        return value
    valid = []
    for row in value:
        try:
            valid.append(row_type.model_validate(row))
        except ValidationError:
            continue
    # An entirely invalid reply must still fail validation.
    return valid or value


NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Timestamp = Annotated[AwareDatetime, AfterValidator(to_utc)]
Money = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]
Count = Annotated[int, Field(ge=0, strict=True)]
Score = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
