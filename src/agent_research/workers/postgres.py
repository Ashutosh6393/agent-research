from sqlalchemy.exc import SQLAlchemyError

from agent_research.llm.router import ModelRouter
from agent_research.observability.metrics import register_research_metrics
from agent_research.observability.runtime import OFF, Observer
from agent_research.reliability.effects import RunEffects
from agent_research.reliability.journal import ExecutionJournal, RecoverableInterruption, RunClaim, StaleClaim
from agent_research.research.interfaces import ContentExtractor, DocumentReader, SearchProvider
from agent_research.research.interfaces import StructuredModelProvider
from agent_research.research.services.run import run_research
from agent_research.research.services.store import ResearchStore


class PostgresQueue:
    def __init__(self, store: ResearchStore):
        self.journal = ExecutionJournal(store)

    def claim_next(self) -> RunClaim | None:
        return self.journal.claim_next()


class PostgresResearchWorker:
    def __init__(self, store: ResearchStore, *, search: SearchProvider, extractor: ContentExtractor,
                 model: StructuredModelProvider | None = None, router: ModelRouter | None = None,
                 quality_review: StructuredModelProvider | None = None, interrupt_before: list[str] | None = None,
                 observer: Observer | None = None, documents: DocumentReader | None = None,
                 research_actions: bool | None = None):
        self.store = store
        self.queue = PostgresQueue(store)
        self.model, self.router = model, router
        self.search, self.extractor = search, extractor
        self.quality_review = quality_review
        self.interrupt_before = interrupt_before
        self.documents, self.research_actions = documents, research_actions
        self.observer = observer or (Observer.offline() if store.settings and store.settings.observability_mode == "offline"
                                     else OFF)
        register_research_metrics(self.observer, store.sessions)

    def run_once(self) -> bool:
        with self.observer.activate():
            claim = self.queue.claim_next()
        if claim is None:
            return False
        effects = RunEffects(self.queue.journal, claim)
        parent = self.observer.restore_link(claim.trace_context)
        with self.observer.activate(), self.observer.span(
            "research.worker", parent=parent, root=parent is None, execution_id=claim.execution_id, job_id=claim.job_id,
            claim=claim.generation, resumed=claim.generation > 1,
        ) as span:
            try:
                if parent is None and (link := self.observer.link()) is not None:
                    self.queue.journal.remember_trace(claim, link)
                with self.observer.span("research.run", job_id=claim.job_id, execution_id=claim.execution_id) as run:
                    result = run_research(claim.owner_id, claim.job_id, store=self.store, model=self.model,
                                          search=self.search, extractor=self.extractor, router=self.router,
                                          quality_review=self.quality_review, managed=effects,
                                          interrupt_before=self.interrupt_before,
                                          documents=self.documents, research_actions=self.research_actions)
                    run.set(outcome=result.outcome)
            except (StaleClaim, RecoverableInterruption, SQLAlchemyError):
                # The next worker can recover the run after this claim expires.
                span.set(outcome="interrupted")
            else:
                span.set(outcome=result.outcome)
        return True
