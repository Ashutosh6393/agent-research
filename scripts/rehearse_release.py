"""Check both Docker images on a fresh local test stack."""

import json
import subprocess
import tempfile
from pathlib import Path
from uuid import UUID, uuid4

from scripts.check_release import ROOT, run_steps

FIXTURE = ("python", "-m", "scripts.release_fixture")


def record_candidate(path: Path, candidate: dict[str, str], *, ready: bool) -> bool:
    if not ready:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        staged = Path(handle.name)
        json.dump(candidate, handle, indent=2)
        handle.write("\n")
    try:
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    return True


def rehearse() -> int:
    project = f"agent-research-release-{uuid4().hex}"
    compose = ("docker", "compose", "--env-file", ".env.example", "-p", project,
               "-f", "compose.release-local.yaml")

    def invoke(*args: str) -> int:
        return subprocess.run((*compose, *args), cwd=ROOT, timeout=240, check=False).returncode

    def capture(*args: str) -> str:
        return subprocess.check_output(args, cwd=ROOT, timeout=90, text=True).strip()

    def check_job() -> int:
        job = str(UUID(capture(*compose, "exec", "-T", "api", *FIXTURE, "submit")))
        return run_steps((
            ("pause the worker after search", lambda: invoke("run", "--rm", "--no-deps", "worker", *FIXTURE, "pause")),
            ("resume with a new worker", lambda: invoke("run", "--rm", "--no-deps", "worker", *FIXTURE, "resume", job)),
            ("restart the API", lambda: invoke("restart", "api")),
            ("wait for the API", lambda: invoke("up", "-d", "--pull", "never", "--wait", "--no-deps", "api")),
            ("read the cited report", lambda: invoke("exec", "-T", "api", *FIXTURE, "report", job)),
        ))

    def postgres(*args: str) -> int:
        return invoke("exec", "-T", "postgres", *args)

    try:
        status = run_steps((
            ("local databases", lambda: invoke("up", "-d", "--pull", "never", "--wait", "postgres", "redis")),
            ("backup before migration", lambda: postgres(
                "pg_dump", "-U", "agent_research", "-Fc", "-f", "/tmp/release-before.dump", "agent_research_test",
            )),
            ("apply schema", lambda: invoke("run", "--rm", "--no-deps", "migrate")),
            ("start the API", lambda: invoke("up", "-d", "--pull", "never", "--wait", "--no-deps", "api")),
            ("seed the test caller", lambda: invoke("exec", "-T", "api", *FIXTURE, "seed")),
            ("rehearse a research job", check_job),
            ("backup the report database", lambda: postgres(
                "pg_dump", "-U", "agent_research", "-Fc", "-f", "/tmp/release-after.dump", "agent_research_test",
            )),
            ("create a fresh restore database", lambda: postgres("createdb", "-U", "agent_research", "release_restore")),
            ("restore the backup", lambda: postgres(
                "pg_restore", "-U", "agent_research", "--exit-on-error", "-d", "release_restore",
                "/tmp/release-after.dump",
            )),
        ))
        if status:
            return status
        count = capture(*compose, "exec", "-T", "postgres", "psql", "-U", "agent_research", "-d",
                        "release_restore", "-Atc", "SELECT count(*) FROM report_citations")
        if count != "1":
            return 1
        manifest = {role: capture("docker", "image", "inspect", "--format", "{{.Id}}", f"agent-research-{role}:local")
                    for role in ("api", "worker")}
        manifest["commit"] = capture("git", "rev-parse", "HEAD")
        record_candidate(ROOT / "implementations" / "09-deployment" / "release-local.json", manifest, ready=True)
        return 0
    finally:
        invoke("down", "--volumes", "--remove-orphans")


if __name__ == "__main__":
    raise SystemExit(rehearse())
