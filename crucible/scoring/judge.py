"""Optional LLM judge.

Deliberately *not* part of the score in v0.1: the rubric is recorded with the
result and rendered in the report as unrun, so the column exists and nobody
mistakes it for a deterministic check.
"""

from __future__ import annotations

import json

from crucible.tasks.schema import Task


def judge_record(task: Task) -> dict | None:
    if task.judge is None:
        return None
    return {"rubric": task.judge.rubric, "status": "not_run", "score": None}


def build_judge_prompt(task: Task, trajectory: dict) -> str:
    steps = json.dumps(trajectory.get("steps", []), indent=2, sort_keys=True)
    return (
        "You are grading an agent trajectory. Answer with a score from 0 to 5 "
        "and one sentence of justification.\n\n"
        f"Rubric: {task.judge.rubric if task.judge else ''}\n\n"
        f"Task prompt: {task.prompt}\n\nTrajectory:\n{steps}"
    )
