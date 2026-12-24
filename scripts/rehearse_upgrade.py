"""Upgrade from the previous images and return to them, on a fresh local test stack.

Tag the images of the last release `previous` and the new ones `local` first.
"""

import os
import subprocess
from uuid import UUID, uuid4

from scripts.check_release import ROOT, run_steps
from scripts.rehearse_release import FIXTURE

OLD_REVISION, NEW_REVISION = "0009_research_run_stage", "0010_report_approval"
ROWS = "SELECT (SELECT count(*) FROM research_runs), (SELECT count(*) FROM research_reports), " \
       "(SELECT count(*) FROM research_run_attempts)"


class Stack:
    """One throwaway Compose project whose API and worker images can be swapped."""

    def __init__(self) -> None:
        self.release = "previous"
        self.jobs: dict[str, str] = {}
        self.compose = ("docker", "compose", "--env-file", ".env.example",
                        "-p", f"agent-research-upgrade-{uuid4().hex}", "-f", "compose.release-local.yaml")

    def _run(self, args: tuple[str, ...], *, capture: bool = False) -> subprocess.CompletedProcess:
        return subprocess.run((*self.compose, *args), cwd=ROOT, timeout=240, check=False, text=True,
                              stdout=subprocess.PIPE if capture else None,
                              env={**os.environ, "AGENT_RESEARCH_RELEASE_TAG": self.release})

    def __call__(self, *args: str) -> int:
        return self._run(args).returncode

    def up(self, *services: str) -> int:
        return self("up", "-d", "--pull", "never", "--wait", "--no-deps", *services)

    def alembic(self, *args: str) -> int:
        return self("run", "--rm", "--no-deps", "migrate", "python", "-m", "alembic", *args)

    def swap(self, release: str, *alembic: str) -> int:
        """Stop the API, change the schema or its marker with the newer image, then start the other release."""
        if self("stop", "api"):
            return 1
        self.release = "local"
        if self.alembic(*alembic):
            return 1
        self.release = release
        return self.up("api")

    def submit(self, name: str) -> int:
        reply = self._run(("exec", "-T", "api", *FIXTURE, "submit", "--key", name), capture=True)
        if reply.returncode == 0:
            self.jobs[name] = str(UUID(reply.stdout.strip()))
        return reply.returncode

    def begin(self) -> int:
        """Let one worker take the next queued job and stop after its search."""
        return self("run", "--rm", "--no-deps", "worker", *FIXTURE, "pause")

    def finish(self, name: str) -> int:
        """Finish a started job. The fixture fails if the saved search is repeated."""
        return self("run", "--rm", "--no-deps", "worker", *FIXTURE, "resume", self.jobs[name])

    def read(self, *names: str) -> int:
        return max(self("exec", "-T", "api", *FIXTURE, "report", self.jobs[name]) for name in names)

    def rollback_check(self, expected: int) -> int:
        found = self("exec", "-T", "api", "python", "-m", "agent_research.deployment.rollback")
        return int(found != expected)

    def rows(self) -> str:
        return self._run(("exec", "-T", "postgres", "psql", "-U", "agent_research", "-d", "agent_research_test",
                          "-Atc", ROWS), capture=True).stdout.strip()


def rehearse() -> int:
    for role in ("api", "worker"):
        for tag in ("previous", "local"):
            if subprocess.run(("docker", "image", "inspect", f"agent-research-{role}:{tag}"),
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False).returncode:
                print(f"Missing image agent-research-{role}:{tag}.")
                return 1
    stack = Stack()
    kept: list[str] = []

    def back() -> int:
        kept.append(stack.rows())
        return stack.swap("previous", "stamp", OLD_REVISION)

    def nothing_lost() -> int:
        return int(not kept[0] or stack.rows() != kept[0])

    try:
        return run_steps((
            ("local databases", lambda: stack.up("postgres", "redis")),
            ("previous schema", lambda: stack.alembic("upgrade", "head")),
            ("previous API", lambda: stack.up("api")),
            ("test caller", lambda: stack("exec", "-T", "api", *FIXTURE, "seed")),
            ("finish a job on the previous release",
             lambda: stack.submit("finished") or stack.begin() or stack.finish("finished")),
            ("leave a job halfway", lambda: stack.submit("halfway") or stack.begin()),
            ("leave a job queued", lambda: stack.submit("queued")),
            ("upgrade to the new release", lambda: stack.swap("local", "upgrade", "head")),
            ("read the old report", lambda: stack.read("finished")),
            ("refuse a rollback while a job is unfinished", lambda: stack.rollback_check(1)),
            ("finish both old jobs", lambda: stack.begin() or stack.finish("halfway") or stack.finish("queued")),
            ("read both reports", lambda: stack.read("halfway", "queued")),
            ("queue a new job", lambda: stack.submit("new")),
            ("allow a rollback", lambda: stack.rollback_check(0)),
            ("return to the previous release", back),
            ("keep every saved row", nothing_lost),
            ("finish the new job on the previous release", lambda: stack.begin() or stack.finish("new")),
            ("read all reports", lambda: stack.read(*stack.jobs)),
            ("return to the new release", lambda: stack.swap("local", "stamp", NEW_REVISION)),
            ("read all reports again", lambda: stack.read(*stack.jobs)),
        ))
    finally:
        stack("down", "--volumes", "--remove-orphans")


if __name__ == "__main__":
    raise SystemExit(rehearse())
