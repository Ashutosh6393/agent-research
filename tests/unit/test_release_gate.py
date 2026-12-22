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
