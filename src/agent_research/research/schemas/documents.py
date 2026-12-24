from typing import Annotated
from uuid import UUID

from pydantic import StringConstraints

from .common import NonBlank, ResearchData, Timestamp

# These values become part of a source address, so they cannot hold separators.
SafeName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")]


class DocumentInfo(ResearchData):
    document_id: SafeName
    title: NonBlank
    version: SafeName
    updated_at: Timestamp


class DocumentText(DocumentInfo):
    text: NonBlank


class InternalDocument(DocumentText):
    allowed_owner_ids: list[UUID]
