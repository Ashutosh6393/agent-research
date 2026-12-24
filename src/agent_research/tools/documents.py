"""Local test documents. Phase 6 adds the access rules needed for real document sources."""

from collections.abc import Iterable
from uuid import UUID

from agent_research.guardrails.tools import authorize_document
from agent_research.research.schemas.documents import DocumentInfo, DocumentText, InternalDocument


class LocalDocuments:
    def __init__(self, documents: Iterable[InternalDocument]):
        rows = [InternalDocument.model_validate(item) for item in documents]
        self._documents = {item.document_id: item for item in rows}
        if len(self._documents) != len(rows):
            raise ValueError("Document IDs must be unique")

    def list_documents(self, owner_id: UUID) -> list[DocumentInfo]:
        return [DocumentInfo.model_validate(item.model_dump(include=set(DocumentInfo.model_fields)))
                for item in self._documents.values() if owner_id in item.allowed_owner_ids]

    def read_document(self, owner_id: UUID, document_id: str) -> DocumentText:
        authorize_document(document_id, self.list_documents(owner_id))
        return DocumentText.model_validate(self._documents[document_id].model_dump(exclude={"allowed_owner_ids"}))
