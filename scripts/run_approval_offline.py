"""Pause a report for approval, then edit and send it, or lose access before the send. No outside calls."""

import argparse
import json

from uuid import UUID

from fastapi.testclient import TestClient
from sqlalchemy import text

from agent_research.agent.nodes.reporting import ReportDraft
from agent_research.research.schemas.documents import InternalDocument
from agent_research.tools.delivery import LocalOutbox
from agent_research.tools.documents import LocalDocuments
from agent_research.workers.delivery import DeliveryWorker
from agent_research.workers.postgres import PostgresResearchWorker
from scripts.record_workflow_baseline import HEADERS, local_app, temporary_store
from scripts.run_actions_offline import DOCUMENTS, FixedActionModel, FixedPage, FixedSearch
from scripts.run_recovery_offline import local_url

OWNER = UUID("00000000-0000-4000-8000-000000000001")
READER = "reader@example.com"


class EditingModel(FixedActionModel):
    """Shorten the finding when the owner asks for an edit."""

    def generate_structured(self, task, schema):
        data, usage = super().generate_structured(task, schema)
        if schema is ReportDraft and "edit_notes" in task:
            data["findings"][0]["statement"] = "The Basic plan costs 5 euros."
        return data, usage


def allowed(_owner: UUID, recipient: str) -> bool:
    return recipient == READER


def lose_access() -> None:
    """Approve a report that used an internal document, then take the document away before the send."""
    model, outbox = FixedActionModel("compare"), LocalOutbox()
    rows = json.loads(DOCUMENTS.read_text(encoding="utf-8"))
    documents = LocalDocuments(InternalDocument.model_validate(row) for row in rows)
    with temporary_store(local_url()) as (store, _):
        with store.sessions.begin() as session:
            session.execute(text("INSERT INTO users (id) VALUES (:id)"), {"id": OWNER})
        app = local_app(store, OWNER)
        app.state.recipient_allowed, app.state.documents = allowed, documents
        with TestClient(app) as api:
            reply = api.post("/api/v1/research", headers={**HEADERS, "Idempotency-Key": "revoked"},
                             json={"query": "What will the Basic plan cost our team?", "deliver_to": READER})
            reply.raise_for_status()
            path = f"/api/v1/research/{reply.json()['job_id']}"
            PostgresResearchWorker(store, model=model, quality_review=model, search=FixedSearch(),
                                   extractor=FixedPage(), documents=documents, research_actions=True).run_once()
            review = {"draft_version": 1, "decision": "approve"}
            print(f"Approved: {api.post(f'{path}/review', headers=HEADERS, json=review).json()['status']}")
            app.state.documents = LocalDocuments([])
            DeliveryWorker(store, sender=outbox, recipient_allowed=allowed, documents=app.state.documents).run_once()
            print("Access removed before the send")
            print(f"Delivery: {api.get(path, headers=HEADERS).json()['delivery']['status']}, "
                  f"messages sent: {len(outbox.sent)}")
            denied = api.get(f"{path}/report", headers=HEADERS)
            print(f"Reading the report: {denied.status_code} {denied.json()['error']['code']}")


def edit_and_send() -> None:
    model, outbox = EditingModel("compare"), LocalOutbox()
    with temporary_store(local_url()) as (store, _):
        with store.sessions.begin() as session:
            session.execute(text("INSERT INTO users (id) VALUES (:id)"), {"id": OWNER})

        def new_worker() -> PostgresResearchWorker:
            return PostgresResearchWorker(store, model=model, quality_review=model, search=FixedSearch(),
                                          extractor=FixedPage(), research_actions=False)

        app = local_app(store, OWNER)
        app.state.recipient_allowed = allowed
        delivery = DeliveryWorker(store, sender=outbox, recipient_allowed=allowed)
        with TestClient(app) as api:
            reply = api.post("/api/v1/research", headers={**HEADERS, "Idempotency-Key": "approval"},
                             json={"query": "What does the Basic plan cost?", "deliver_to": READER})
            reply.raise_for_status()
            path = f"/api/v1/research/{reply.json()['job_id']}"

            def show(label: str) -> None:
                status = api.get(path, headers=HEADERS).json()["status"]
                draft = api.get(f"{path}/draft", headers=HEADERS).json()
                delivery.run_once()
                print(f"{label}: {status}, draft {draft['draft_version']}, messages sent: {len(outbox.sent)}")
                print(f"  {draft['report']['data']['key_findings'][0]['statement']}")

            def decide(**review) -> int:
                return api.post(f"{path}/review", headers=HEADERS, json=review).status_code

            new_worker().run_once()
            show("Waiting")
            decide(draft_version=1, decision="request_edits", notes="Make it shorter.")
            # A new worker continues the saved run.
            new_worker().run_once()
            show("Edited")
            print(f"Approving the old draft returns {decide(draft_version=1, decision='approve')}")
            decide(draft_version=2, decision="approve")
            show("Approved")
            delivery.run_once()
            print(f"Checked again, messages sent: {len(outbox.sent)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["edit", "revoked"], default="edit")
    {"edit": edit_and_send, "revoked": lose_access}[parser.parse_args().case]()


if __name__ == "__main__":
    main()
