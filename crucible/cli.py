"""Command line: crucible run / score / replay / report."""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

from crucible.config import get_settings
from crucible.envs import EnvError
from crucible.report.render import render_markdown
from crucible.runner import TrialError, rescore, run_grid
from crucible.store import Store
from crucible.tasks.registry import Registry
from crucible.tasks.schema import TaskError
from crucible.util import parse_seeds


def _split(value: str | None) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def _progress(result: dict, index: int, total: int) -> None:
    mark = (
        "PASS" if result.get("passed") else ("ERR " if result.get("status") == "error" else "fail")
    )
    detail = (
        f"${result.get('cost_usd', 0):.4f} {result.get('latency_s', 0):.2f}s"
        if result.get("status") != "error"
        else result.get("error", {}).get("kind", "error")
    )
    print(
        f"[{index:>3}/{total}] {mark} {result['agent']:<10} {result['task_id']:<34} "
        f"seed={result['seed']:<3} {detail}",
        file=sys.stderr,
    )


def _run(args: argparse.Namespace) -> int:
    settings = get_settings(args.home)
    registry = Registry(settings.tasks_dir)
    tasks = registry.select(args.suite, _split(args.tasks))
    agents = _split(args.agent) or ["react"]
    seeds = parse_seeds(args.seeds)

    total = len(tasks) * len(agents) * len(seeds)
    counter = {"n": 0}

    def on_trial(result: dict) -> None:
        counter["n"] += 1
        _progress(result, counter["n"], total)

    run_id = run_grid(
        settings,
        tasks,
        agents=agents,
        backend=args.backend,
        seeds=seeds,
        model=args.model,
        fresh=args.fresh,
        on_trial=on_trial,
    )
    store = Store(settings)
    results = store.results_for_run(run_id)
    meta = store.run_meta(run_id)
    print(
        render_markdown(
            results,
            resamples=settings.bootstrap_resamples,
            run_id=run_id,
            meta=meta.get("meta") if meta else None,
        )
    )
    print(f"Run id: `{run_id}` | results in `{settings.results_dir}`")
    return 0


def _score(args: argparse.Namespace, *, replay: bool) -> int:
    settings = get_settings(args.home)
    store = Store(settings)
    trial_ids = [args.trial_id] if args.trial_id else None
    if trial_ids and args.latest:
        print("error: pass a trial id or --latest, not both", file=sys.stderr)
        return 2

    def on_trial(result: dict) -> None:
        mark = "PASS" if result["passed"] else "fail"
        print(
            f"{mark} {result['task_id']:<34} {result['agent']:<10} seed={result['seed']}",
            file=sys.stderr,
        )

    if replay:
        source = args.trial_id or f"run {args.run or 'latest'}"
        print(f"replaying recorded trajectory from {source} (no model calls)", file=sys.stderr)

    new_run = rescore(
        settings,
        trial_ids=trial_ids,
        run_id=args.run,
        store=store,
        on_trial=on_trial,
    )
    results = store.results_for_run(new_run)
    meta = store.run_meta(new_run)
    print(
        render_markdown(
            results,
            resamples=settings.bootstrap_resamples,
            run_id=new_run,
            meta=meta.get("meta") if meta else None,
        )
    )
    return 0


def _report(args: argparse.Namespace) -> int:
    settings = get_settings(args.home)
    store = Store(settings)
    run_id = args.run or store.latest_run_id()
    if not run_id:
        print("error: no runs found", file=sys.stderr)
        return 1
    results = store.results_for_run(run_id)
    if not results:
        print(f"error: no results for run {run_id!r}", file=sys.stderr)
        return 1
    meta = store.run_meta(run_id)
    text = render_markdown(
        results,
        resamples=settings.bootstrap_resamples,
        run_id=run_id,
        meta=meta.get("meta") if meta else None,
    )
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out}", file=sys.stderr)
    print(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="crucible",
        description="Agent eval harness: define a task in YAML, get a reproducible score.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="generate and score a task x agent x seed grid")
    run.add_argument("--suite", default="vend")
    run.add_argument("--tasks", help="comma-separated task ids (default: the whole suite)")
    run.add_argument("--agent", default="react", help="react or do-nothing, or comma-separated")
    run.add_argument("--backend", default="offline", choices=["offline", "openai", "ollama"])
    run.add_argument("--seeds", default="3", help="count (3), range (0-9) or list (0,3,7)")
    run.add_argument("--model", help="model name for openai/ollama backends")
    run.add_argument("--fresh", action="store_true", help="ignore cached trajectories")
    run.add_argument("--home", help="crucible home directory (default: ./.crucible)")
    run.set_defaults(func=_run)

    for name, replay in (("score", False), ("replay", True)):
        command = sub.add_parser(
            name,
            help="re-score recorded trajectories without calling a model"
            if not replay
            else "re-score a recorded trajectory (exact and free)",
        )
        command.add_argument("trial_id", nargs="?", help="one trial id; default: whole run")
        command.add_argument("--run", help="run id (default: latest run)")
        command.add_argument("--latest", action="store_true", help="re-score the latest run")
        command.add_argument("--home", help="crucible home directory")
        command.set_defaults(func=lambda args, replay=replay: _score(args, replay=replay))

    report = sub.add_parser("report", help="render a markdown report for a run")
    report.add_argument("--run", help="run id (default: latest)")
    report.add_argument("--out", help="write markdown to a file")
    report.add_argument("--home", help="crucible home directory")
    report.set_defaults(func=_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (TaskError, TrialError, EnvError, ValueError, FileNotFoundError, sqlite3.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
