import re
from pathlib import Path


def test_dockerfile_has_api_and_worker_targets():
    dockerfile = Path(__file__).resolve().parents[2] / "Dockerfile"
    targets = set(re.findall(r"^FROM\s+[^\n]+\s+AS\s+(\w+)\s*$", dockerfile.read_text(), re.MULTILINE))
    assert {"api", "worker"} <= targets
