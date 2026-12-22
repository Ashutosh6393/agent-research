"""Run local release checks without downloads or model calls."""

import argparse
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_steps(steps: Iterable[tuple[str, Callable[[], int]]]) -> int:
    for name, run in steps:
        print(f"Checking {name}", flush=True)
        if result := run():
            print(f"Release check failed: {name}", file=sys.stderr)
            return result
    return 0


def command(*args: str) -> int:
    try:
        return subprocess.run(args, cwd=ROOT, check=False).returncode
    except OSError:
        return 1


def local_database() -> bool:
    from scripts.run_recovery_offline import local_url

    try:
        local_url()
    except (SystemExit, ValueError):
        print("Set AGENT_RESEARCH_TEST_DATABASE_URL to the dedicated local test database.", file=sys.stderr)
        return False
    return True


def image_inputs() -> dict[str, str]:
    images = {name: os.environ.get(f"AGENT_RESEARCH_{name}", "") for name in ("PYTHON_IMAGE", "UV_IMAGE")}
    for name, reference in images.items():
        if not re.fullmatch(r"[^\s]+@sha256:[0-9a-f]{64}", reference):
            raise ValueError(f"Set AGENT_RESEARCH_{name} to a cached image reference with its exact digest.")
        if subprocess.run(("docker", "image", "inspect", reference), stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, check=False).returncode:
            raise ValueError(f"Cached image missing for AGENT_RESEARCH_{name}.")
    return images


def build_images() -> int:
    try:
        images = image_inputs()
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    build_args = [item for name, value in images.items() for item in ("--build-arg", f"{name}={value}")]
    return run_steps((
        (f"build {role}", lambda role=role: command(
            "docker", "build", "--network", "none", "--pull=false", "--target", role, *build_args,
            "--build-arg", "UV_OFFLINE=1", "-t", f"agent-research-{role}:local", ".",
        )) for role in ("api", "worker")
    ))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", required=True)
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args()
    if not local_database():
        return 1
    type_checker = shutil.which("pyrefly") or str(Path(sys.executable).with_name(
        "pyrefly.exe" if sys.platform == "win32" else "pyrefly",
    ))
    checks = [
        ("lint", lambda: command("git", "diff", "--check")),
        ("types", lambda: command(type_checker, "check", "--python-interpreter-path", sys.executable,
                                  "src/agent_research", "scripts")),
        ("unit", lambda: command(sys.executable, "-m", "pytest", "-q", "tests/unit")),
        ("integration", lambda: command(sys.executable, "-m", "pytest", "-q", "tests/integration")),
        ("safety", lambda: command(sys.executable, "-m", "pytest", "-q", "tests/unit/test_tool_guardrails.py",
                                   "tests/unit/test_security_input.py", "tests/integration/test_research_security.py")),
        ("fast evaluation", lambda: command(sys.executable, "-m", "scripts.run_evaluation_offline", "--profile", "fast")),
        ("full evaluation", lambda: command(sys.executable, "-m", "scripts.run_evaluation_offline", "--profile", "full")),
    ]
    if not args.checks_only:
        checks.append(("images", build_images))
        checks.append(("container rehearsal", lambda: command(sys.executable, "-m", "scripts.rehearse_release")))
    return run_steps(checks)


if __name__ == "__main__":
    raise SystemExit(main())
