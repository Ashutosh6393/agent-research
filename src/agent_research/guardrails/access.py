"""Decide whether an owner may still use the internal documents behind a report."""

import logging
from collections.abc import Iterable
from uuid import UUID

from agent_research.research.interfaces import DocumentReader
from agent_research.research.schemas import Source
from agent_research.research.schemas.evidence import DocumentDetails

logger = logging.getLogger(__name__)


def documents_allowed(documents: DocumentReader | None, owner_id: UUID, sources: Iterable[Source]) -> bool:
    """Check every document a job read, cited or not. When in doubt, the answer is no."""
    needed = {source.details.document_id for source in sources if isinstance(source.details, DocumentDetails)}
    if not needed:
        return True
    if documents is None:
        return False
    try:
        return needed <= {item.document_id for item in documents.list_documents(owner_id)}
    except Exception:
        logger.warning("document_access_check_failed")
        return False
