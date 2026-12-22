from sqlalchemy.exc import SQLAlchemyError

from agent_research.llm.router import ModelRouter
from agent_research.reliability.effects import RunEffects
from agent_research.reliability.journal import ExecutionJournal, RecoverableInterruption, RunClaim, StaleClaim
from agent_research.research.interfaces import ContentExtractor, SearchProvider, StructuredModelProvider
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
                 quality_review: StructuredModelProvider | None = None, interrupt_before: list[str] | None = None):
        self.store = store
        self.queue = PostgresQueue(store)
        self.model, self.router = model, router
        self.search, self.extractor = search, extractor
        self.quality_review = quality_review
        self.interrupt_before = interrupt_before

    def run_once(self) -> bool:
        claim = self.queue.claim_next()
        if claim is None:
            return False
        effects = RunEffects(self.queue.journal, claim)
        try:
            run_research(claim.owner_id, claim.job_id, store=self.store, model=self.model,
                         search=self.search, extractor=self.extractor, router=self.router,
                         quality_review=self.quality_review, managed=effects, interrupt_before=self.interrupt_before)
        except (StaleClaim, RecoverableInterruption, SQLAlchemyError):
            # The next worker can recover the run after this claim expires.
            pass
        return True
