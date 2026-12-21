from typing import cast
from uuid import uuid4

import pytest

from agent_research.research.repositories import JobNotFound
from agent_research.research.interfaces import ContentExtractor, SearchProvider, StructuredModelProvider
from agent_research.research.services import ResearchStore


def test_owned_request_reaches_planner_only_after_validation():
    from agent_research.research.services.run import run_research

    owner, job = uuid4(), uuid4()

    class Store:
        def get_job(self, owner_id, job_id):
            assert (owner_id, job_id) == (owner, job)
            raise JobNotFound()

    class Provider:
        def __getattr__(self, name):
            pytest.fail(f"Provider was accessed before ownership was checked: {name}")

    with pytest.raises(JobNotFound, match="not_found"):
        run_research(owner, job, store=cast(ResearchStore, Store()), model=cast(StructuredModelProvider, Provider()),
                     search=cast(SearchProvider, Provider()), extractor=cast(ContentExtractor, Provider()))
