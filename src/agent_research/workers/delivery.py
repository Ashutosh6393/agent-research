"""Send approved reports at most once. An unclear result is checked, never sent again."""

import logging
from dataclasses import dataclass
from datetime import timedelta
from typing import Literal
from uuid import UUID

from sqlalchemy import and_, func, or_, select

from agent_research.db.models.recovery import DeliveryRow, RunRow
from agent_research.guardrails.access import documents_allowed
from agent_research.observability.runtime import OFF, Observer
from agent_research.research.interfaces import DocumentReader
from agent_research.research.schemas import ResearchReport, Source
from agent_research.research.services.store import ResearchStore
from agent_research.tools.delivery import DeliveryRefused, RecipientRule, ReportSender

logger = logging.getLogger(__name__)

SEND_LEASE = timedelta(seconds=60)
Result = Literal["sent", "failed", "held"]


@dataclass(frozen=True)
class ClaimedDelivery:
    run_id: UUID
    owner_id: UUID
    job_id: UUID
    report_version: int
    recipient: str
    interrupted: bool
    trace_context: dict | None


def message_body(report: ResearchReport, sources: list[Source]) -> str:
    titles = {source.source_id: f"{source.title}: {source.canonical_url}" for source in sources}
    parts = [report.executive_summary, "Findings:", *(f"- {row.statement}" for row in report.key_findings if row.part != "answer")]
    if report.limitations:
        parts += ["Limits:", *(f"- {note}" for note in report.limitations)]
    parts += ["Sources:", *(f"- {titles[key]}" for key in report.sources if key in titles)]
    return "\n".join(parts)


class DeliveryWorker:
    def __init__(self, store: ResearchStore, *, sender: ReportSender, recipient_allowed: RecipientRule,
                 documents: DocumentReader | None = None, observer: Observer = OFF):
        self.store, self.sender, self.recipient_allowed = store, sender, recipient_allowed
        self.documents, self.observer = documents, observer

    def run_once(self) -> bool:
        claim = self._claim()
        if claim is None:
            return False
        parent = Observer.restore_link(claim.trace_context)
        with self.observer.activate(), self.observer.span(
            "research.delivery", parent=parent, root=parent is None, job_id=claim.job_id, execution_id=claim.run_id,
            resumed=claim.interrupted,
        ) as span:
            result, receipt = self._settle(claim) if claim.interrupted else self._send(claim)
            self._save(claim, result, receipt)
            span.set(outcome=result)
        return True

    def _claim(self) -> ClaimedDelivery | None:
        with self.store.sessions.begin() as session:
            now = session.execute(select(func.clock_timestamp())).scalar_one()
            row = session.scalar(select(DeliveryRow).where(or_(
                DeliveryRow.status == "pending",
                and_(DeliveryRow.status == "sending", DeliveryRow.lease_until <= now),
            )).order_by(DeliveryRow.updated_at).limit(1).with_for_update(skip_locked=True))
            if row is None:
                return None
            interrupted = row.status == "sending"
            row.status, row.lease_until, row.updated_at = "sending", now + SEND_LEASE, now
            run = session.get_one(RunRow, row.run_id)
            return ClaimedDelivery(run.id, run.owner_id, run.job_id, row.report_version, row.recipient, interrupted,
                                   run.trace_context)

    def _send(self, claim: ClaimedDelivery) -> tuple[Result, str | None]:
        try:
            # The rule may have changed since the job was submitted.
            if not self.recipient_allowed(claim.owner_id, claim.recipient):
                return "held", None
            report = self.store.read_report(claim.owner_id, claim.job_id, claim.report_version).data
            sources = self.store.list_sources(claim.owner_id, claim.job_id)
            if not documents_allowed(self.documents, claim.owner_id, sources):
                return "held", None
            body = message_body(report, sources)
        except Exception:
            # Nothing was sent, so a person can decide what to do.
            return "held", None
        try:
            return "sent", self.sender.send(str(claim.run_id), claim.recipient, report.title, body)
        except DeliveryRefused:
            return "failed", None
        except Exception:
            return self._settle(claim)

    def _settle(self, claim: ClaimedDelivery) -> tuple[Result, str | None]:
        try:
            receipt = self.sender.find(str(claim.run_id))
        except Exception:
            receipt = None
        return ("sent", receipt) if receipt is not None else ("held", None)

    def _save(self, claim: ClaimedDelivery, result: Result, receipt: str | None) -> None:
        with self.store.sessions.begin() as session:
            row = session.get_one(DeliveryRow, claim.run_id, with_for_update=True)
            # A slow send can finish after another worker held it. Its receipt settles the question.
            if row.status == "sending" or (row.status == "held" and result == "sent"):
                row.status, row.receipt, row.lease_until = result, receipt[:200] if receipt else None, None
                row.updated_at = session.execute(select(func.clock_timestamp())).scalar_one()
        logger.info("report_delivery execution=%s status=%s", claim.run_id, result)
