"""Pause a report for approval, change it once, approve it, and send it to a local outbox. No outside calls."""

from uuid import UUID

from fastapi.testclient import TestClient
from sqlalchemy import text

from agent_research.agent.nodes.reporting import ReportDraft
from agent_research.tools.delivery import LocalOutbox
from agent_research.workers.delivery import DeliveryWorker
from agent_research.workers.postgres import PostgresResearchWorker
from scripts.record_workflow_baseline import HEADERS, local_app, temporary_store
from scripts.run_actions_offline import FixedActionModel, FixedPage, FixedSearch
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


def main() -> None:
    model, outbox = EditingModel("compare"), LocalOutbox()

    def allowed(_owner: UUID, recipient: str) -> bool:
        return recipient == READER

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


if __name__ == "__main__":
    main()
