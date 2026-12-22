import os

import pytest

from scripts.run_recovery_offline import demo, local_url


@pytest.mark.parametrize(("stop_before", "jobs"), [("extract", 17), ("synthesize", 17), ("verify", 16)])
def test_recovery_benchmark_resumes_in_a_new_process(stop_before, jobs):
    if not os.environ.get("AGENT_RESEARCH_TEST_DATABASE_URL"):
        pytest.skip("Set the URL for a dedicated local PostgreSQL test database")

    assert demo(local_url(), stop_before=stop_before, count=jobs) == jobs
