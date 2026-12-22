import os
import subprocess
from pathlib import Path

import pytest


def test_worker_image_reads_local_html_with_trafilatura():
    image = os.environ.get("AGENT_RESEARCH_TEST_WORKER_IMAGE")
    if not image:
        pytest.skip("Set AGENT_RESEARCH_TEST_WORKER_IMAGE to an already built worker image")

    fixture = Path(__file__).resolve().parents[1] / "fixtures" / "research" / "rail_notice.html"
    read_page = (
        "from pathlib import Path\n"
        "from agent_research.tools.extraction.reader import read_article\n"
        "article = read_article(Path('/rail_notice.html').read_text(encoding='utf-8'))\n"
        "assert article and 'Service stopped on May 3.' in article, article\n"
    )
    result = subprocess.run(
        [
            "docker", "run", "--rm", "--pull", "never", "--network", "none",
            "--mount", f"type=bind,source={fixture},target=/rail_notice.html,readonly",
            "--entrypoint", "python", image, "-c", read_page,
        ],
        capture_output=True, text=True, timeout=90, check=False,
    )
    assert result.returncode == 0, result.stderr
