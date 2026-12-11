from crucible.report.render import render_markdown, summary_rows


def result(task_id, agent="react", passed=True, status="ok", weight=1.0, cost=0.0):
    return {
        "task_id": task_id,
        "agent": agent,
        "suite": "vend",
        "passed": passed,
        "status": status,
        "weight": weight,
        "cost_usd": cost,
        "latency_s": 0.1,
    }


def test_summary_rows_exclude_errors_from_score():
    rows = summary_rows(
        [
            result("t1", passed=True),
            result("t2", passed=False),
            result("t3", status="error"),
        ]
    )
    assert len(rows) == 1
    row = rows[0]
    assert row["score"] == 0.5
    assert row["passes"] == 1
    assert row["trials"] == 2
    assert row["errors"] == 1
    assert row["ci"] != (0.0, 0.0)


def test_summary_rows_use_task_weights():
    rows = summary_rows(
        [
            result("t1", passed=True, weight=3.0),
            result("t2", passed=False, weight=1.0),
        ]
    )
    assert rows[0]["score"] == 0.75


def test_render_shows_error_accounting():
    markdown = render_markdown(
        [
            result("t1", passed=True),
            result("t2", status="error"),
        ],
        resamples=50,
        run_id="run-1",
        meta={"seeds": [0], "tasks": ["t1", "t2"], "model": "offline-reference"},
    )
    assert "## Run `run-1`" in markdown
    assert "1/1" in markdown
    assert "1/2 trials scored" in markdown
    assert "excluded from scores" in markdown


def test_render_marks_unscored_task_with_a_dash():
    markdown = render_markdown([result("t1", status="error")], resamples=50)
    assert "| t1 | 1 | - |" in markdown
