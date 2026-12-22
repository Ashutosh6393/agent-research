def test_failing_integration_check_prevents_build():
    from scripts.check_release import run_steps

    called = []

    def integration():
        called.append("integration")
        return 1

    steps = [
        ("integration", integration),
        ("build", lambda: called.append("build") or 0),
        ("deploy", lambda: called.append("deploy") or 0),
    ]
    assert run_steps(steps) != 0
    assert called == ["integration"]


def test_release_fails_when_required_evaluation_is_skipped(monkeypatch):
    from pathlib import Path

    from scripts import check_release

    def skipped(*args):
        assert args[-1] == "tests/unit/test_evaluation.py"
        report = next(arg.split("=", 1)[1] for arg in args if arg.startswith("--junitxml="))
        Path(report).write_text(
            '<testsuites><testsuite><testcase name="required_evaluation">'
            '<skipped message="tool unavailable"/></testcase></testsuite></testsuites>',
            encoding="utf-8",
        )
        return 0

    monkeypatch.setattr(check_release, "command", skipped)
    assert check_release.run_required_pytest("tests/unit/test_evaluation.py") != 0
