from datetime import datetime, timezone
from uuid import uuid4

import pytest
from pydantic import ValidationError

from agent_research.guardrails.tools import ToolDenied, authorize_document
from agent_research.research.schemas import Source
from agent_research.tools.documents import InternalDocument, LocalDocuments

NOW = datetime(2026, 1, 5, tzinfo=timezone.utc)


def document(**changes):
    return InternalDocument.model_validate({
        "document_id": "team-seats", "title": "Team seats", "version": "3", "updated_at": NOW,
        "allowed_owner_ids": [], "text": "The team needs 12 seats."} | changes)


def test_only_listed_owners_can_list_or_read():
    owner = uuid4()
    documents = LocalDocuments([document(allowed_owner_ids=[owner])])
    assert [item.document_id for item in documents.list_documents(owner)] == ["team-seats"]
    assert documents.read_document(owner, "team-seats").text == "The team needs 12 seats."
    stranger = uuid4()
    assert documents.list_documents(stranger) == []
    for name in ("team-seats", "missing"):
        with pytest.raises(ToolDenied, match="^document_not_available$"):
            documents.read_document(stranger, name)


def test_a_document_with_no_owner_list_is_private():
    fields = document().model_dump()
    del fields["allowed_owner_ids"]
    with pytest.raises(ValidationError):
        InternalDocument.model_validate(fields)
    with pytest.raises(ToolDenied, match="document_not_available"):
        authorize_document("team-seats", LocalDocuments([document()]).list_documents(uuid4()))


@pytest.mark.parametrize("change", [{"document_id": "../secret"}, {"document_id": "a/b"}, {"version": "1/2"}])
def test_document_names_cannot_change_the_origin_address(change):
    with pytest.raises(ValidationError):
        document(**change)


def test_a_document_id_can_appear_only_once():
    with pytest.raises(ValueError, match="unique"):
        LocalDocuments([document(), document(version="4")])


def test_source_origin_must_match_its_details():
    base = {"title": "Team seats", "retrieval_timestamp": NOW, "extraction_status": "pending"}
    details = {"kind": "document", "document_id": "team-seats", "version": "3"}
    web = Source.model_validate(base | {"canonical_url": "https://example.com/a"})
    assert "details" not in web.model_dump(mode="json")
    saved = Source.model_validate(base | {"canonical_url": "document://local/team-seats/3", "details": details})
    assert Source.model_validate(saved.model_dump(mode="json")) == saved
    for url, data in [("document://local/team-seats/3", None), ("https://example.com/a", details),
                      ("calculation://local/1", details), ("file://local/etc", None)]:
        with pytest.raises(ValidationError):
            Source.model_validate(base | {"canonical_url": url, "details": data})
