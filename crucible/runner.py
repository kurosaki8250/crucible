"""The runner: task x agent x backend x seeds -> trajectories -> scores.

Two stages, deliberately:

* ``generate`` calls the agent until the env is done, then stores the full
  trajectory under a content hash.
* ``score`` applies the task's checks to that recorded trajectory. It never
  constructs a model client.

Changing a check therefore costs nothing; changing anything that affects the
conversation invalidates the cache.
"""

from __future__ import annotations

import random
import subprocess
import time
import uuid
from dataclasses import dataclass
from functools import lru_cache

from crucible.agents import agent_identity, make_agent
from crucible.backends import ProviderError, make_backend
from crucible.config import REPO_ROOT, Settings
from crucible.envs import EnvError, make_env
from crucible.scoring.checks import evaluate_budget, evaluate_checks
from crucible.scoring.judge import judge_record
from crucible.store import Store
from crucible.tasks.schema import Task
from crucible.util import sha256_json, short_hash, utc_now

SCHEMA_VERSION = 1
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 200


class TrialError(RuntimeError):
    def __init__(self, kind: str, message: str, *, partial: dict | None = None):
        super().__init__(message)
        self.kind = kind  # "provider" | "harness"
        self.partial = partial or {}


@dataclass(frozen=True)
class TrialSpec:
    task: Task
    agent: str
    backend: str
    model: str
    seed: int


def resolve_model(backend: str, model: str | None) -> str:
    if backend == "offline":
        return "offline-reference"
    if backend == "openai":
        return model or "gpt-4o-mini"
    if backend == "ollama":
        return model or "llama3.1"
    return "none"


def generation_key(spec: TrialSpec) -> str:
    env = make_env(spec.task.setup.env)
    return sha256_json(
        {
            "schema_version": SCHEMA_VERSION,
            "task": {
                "id": spec.task.id,
                "suite": spec.task.suite,
                "prompt": spec.task.prompt,
                "setup": spec.task.setup.to_dict(),
                "budget": spec.task.budget.to_dict(),
            },
            "seed": spec.seed,
            "env_version": env.version,
            "agent": agent_identity(
                spec.agent, backend_name=spec.backend, model=spec.model
            ),
            "backend": {
                "name": spec.backend,
                "model": spec.model,
                "sampling": {
                    "temperature": DEFAULT_TEMPERATURE,
                    "max_tokens": DEFAULT_MAX_TOKENS,
                },
            },
        }
    )


def _build_backend(name: str, model: str):
    if name == "offline":
        return make_backend("offline")
    if name in ("openai", "ollama"):
        return make_backend(name, model=model)
    raise TrialError("harness", f"unknown backend {name!r}")


@lru_cache(maxsize=1)
def _git_state() -> dict:
    def run(*args: str) -> str | None:
        try:
            return subprocess.run(
                ["git", "-C", str(REPO_ROOT), *args],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    sha = run("rev-parse", "HEAD")
    if not sha:
        return {"sha": None, "dirty": None}
    status = run("status", "--porcelain")
    return {"sha": sha, "dirty": bool(status) if status is not None else None}


def _usage(agent, steps: list[dict], started: float, settings: Settings, spec: TrialSpec) -> dict:
    stats = agent.stats()
    pricing = settings.price_status(spec.model)
    price_in, price_out = settings.price(spec.model)
    cost_usd = (
        stats.prompt_tokens / 1000.0 * price_in
        + stats.completion_tokens / 1000.0 * price_out
    )
    return {
        "cost_usd": round(cost_usd, 8),
        "pricing": pricing,
        "latency_s": round(stats.latency_s, 4),
        "wall_s": round(time.perf_counter() - started, 4),
        "tokens": {
            "prompt": stats.prompt_tokens,
            "completion": stats.completion_tokens,
            "calls": stats.calls,
            "parse_failures": stats.parse_failures,
        },
        "steps": len(steps),
    }


def generate(spec: TrialSpec, settings: Settings) -> dict:
    """Run one trial to completion and return its trajectory (no scoring)."""
    task = spec.task
    env = make_env(task.setup.env)
    config = dict(task.setup.config)
    config["max_steps"] = task.budget.steps

    backend = _build_backend(spec.backend, spec.model)
    agent = make_agent(spec.agent, backend)

    started = time.perf_counter()
    deadline = started + task.budget.timeout_s
    observation = env.reset(seed=spec.seed, config=config)
    agent.start(task.prompt, spec.seed)
    steps: list[dict] = []
    timed_out = False

    while not env.done:
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            timed_out = True
            break

        try:
            action = _act_with_retries(agent, observation, settings, timeout_s=remaining)
        except TrialError as exc:
            # Keep the tokens and wall time spent before the failure so the
            # error trial can report its real cost instead of zero.
            exc.partial = _usage(agent, steps, started, settings, spec)
            raise
        result = env.step(action)
        steps.append(
            {
                "step": len(steps) + 1,
                "observation": observation,
                "action": action,
                "reward": result.reward,
                "done": result.done,
                "info": result.info,
            }
        )
        observation = result.observation

    usage = _usage(agent, steps, started, settings, spec)
    if time.perf_counter() > deadline:
        timed_out = True

    return {
        "task_id": task.id,
        "suite": task.suite,
        "seed": spec.seed,
        "agent": spec.agent,
        "backend": spec.backend,
        "model": spec.model,
        "provider_model": getattr(backend, "last_model", spec.model),
        "pricing": usage["pricing"],
        "steps": steps,
        "final_state": env.snapshot(),
        "timed_out": timed_out,
        "wall_s": usage["wall_s"],
        "tokens": usage["tokens"],
        "cost_usd": usage["cost_usd"],
        "latency_s": usage["latency_s"],
        "agent_version": agent.version,
        "created": utc_now(),
    }


def _act_with_retries(
    agent, observation: dict, settings: Settings, *, timeout_s: float | None = None
) -> dict:
    attempts = settings.max_retries + 1
    last_error: ProviderError | None = None
    for attempt in range(attempts):
        try:
            return agent.act(observation, timeout_s=timeout_s)
        except ProviderError as exc:
            last_error = exc
            if exc.fatal or attempt >= attempts - 1:
                raise TrialError("provider", str(exc)) from exc
            delay = 0.25 * (2**attempt) + random.uniform(0.0, 0.1)
            time.sleep(min(delay, max(0.0, timeout_s or delay)))
    raise TrialError("provider", str(last_error) if last_error else "provider failed")


def score_trial(
    task: Task, trajectory: dict, *, run_id: str, gen_key: str, settings: Settings
) -> dict:
    """Apply the task's checks and budget to a recorded trajectory."""
    checks = evaluate_checks(task, trajectory)
    budget_ok, budget_reasons = evaluate_budget(
        task,
        trajectory,
        float(trajectory.get("cost_usd", 0.0)),
        float(trajectory.get("wall_s", 0.0)),
    )
    passed = bool(checks) and all(check.passed for check in checks) and budget_ok
    checks_hash = sha256_json(
        {
            "checks": [check.to_dict() for check in task.checks],
            "weight": task.weight,
            "schema_version": SCHEMA_VERSION,
        }
    )
    trial_id = short_hash(
        sha256_json({"gen_key": gen_key, "checks_hash": checks_hash, "run_id": run_id}), 16
    )
    return {
        "trial_id": trial_id,
        "run_id": run_id,
        "gen_key": gen_key,
        "task_id": task.id,
        "suite": task.suite,
        "agent": trajectory["agent"],
        "backend": trajectory["backend"],
        "model": trajectory["model"],
        "provider_model": trajectory.get("provider_model"),
        "pricing": trajectory.get("pricing", settings.price_status(trajectory["model"])),
        "seed": trajectory["seed"],
        "trajectory_sha256": sha256_json(trajectory),
        "status": "ok",
        "passed": passed,
        "score": 1.0 if passed else 0.0,
        "weight": task.weight,
        "checks": [check.to_dict() for check in checks],
        "budget": {"passed": budget_ok, "reasons": budget_reasons},
        "cost_usd": trajectory.get("cost_usd", 0.0),
        "latency_s": trajectory.get("latency_s", 0.0),
        "wall_s": trajectory.get("wall_s", 0.0),
        "tokens": trajectory.get("tokens", {}),
        "steps": len(trajectory.get("steps", [])),
        "final_state": trajectory.get("final_state", {}),
        "judge": judge_record(task),
        "git": _git_state(),
        "created": utc_now(),
        "trajectory": trajectory,
    }


def error_trial(
    spec: TrialSpec, error: TrialError, *, run_id: str, gen_key: str
) -> dict:
    partial = error.partial
    return {
        "trial_id": short_hash(
            sha256_json(
                {
                    "gen_key": gen_key,
                    "error_kind": error.kind,
                    "step": int(partial.get("steps", 0)),
                    "run_id": run_id,
                }
            ),
            16,
        ),
        "run_id": run_id,
        "gen_key": gen_key,
        "task_id": spec.task.id,
        "suite": spec.task.suite,
        "agent": spec.agent,
        "backend": spec.backend,
        "model": spec.model,
        "seed": spec.seed,
        "status": "error",
        "passed": False,
        "score": 0.0,
        "weight": spec.task.weight,
        "checks": [],
        "budget": {"passed": False, "reasons": []},
        "cost_usd": float(partial.get("cost_usd", 0.0)),
        "latency_s": float(partial.get("latency_s", 0.0)),
        "wall_s": float(partial.get("wall_s", 0.0)),
        "tokens": partial.get("tokens", {}),
        "steps": int(partial.get("steps", 0)),
        "final_state": {},
        "judge": None,
        "error": {"kind": error.kind, "message": str(error)},
        "git": _git_state(),
        "created": utc_now(),
    }


def new_run_id() -> str:
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    return f"{stamp}-{uuid.uuid4().hex[:6]}"


def run_grid(
    settings: Settings,
    tasks: list[Task],
    *,
    agents: list[str],
    backend: str,
    seeds: list[int],
    model: str | None = None,
    fresh: bool = False,
    store: Store | None = None,
    on_trial=None,
    run_id: str | None = None,
) -> str:
    """Generate (or reuse) and score the full grid. Returns the run id."""
    store = store or Store(settings)
    run_id = run_id or new_run_id()
    model_name = resolve_model(backend, model)
    store.create_run(
        run_id,
        suite=tasks[0].suite if tasks else "",
        agents=agents,
        backend=backend,
        meta={
            "seeds": seeds,
            "tasks": [task.id for task in tasks],
            "model": model_name,
            "git": _git_state(),
        },
    )

    for task in tasks:
        for agent_name in agents:
            for seed in seeds:
                spec = TrialSpec(
                    task=task, agent=agent_name, backend=backend, model=model_name, seed=seed
                )
                try:
                    gen_key = generation_key(spec)
                except (EnvError, ValueError) as exc:
                    fallback_key = sha256_json(
                        {"fallback": task.id, "seed": seed, "agent": agent_name}
                    )
                    result = error_trial(
                        spec,
                        TrialError("harness", f"{type(exc).__name__}: {exc}"),
                        run_id=run_id,
                        gen_key=fallback_key,
                    )
                    store.save_result(result)
                    if on_trial:
                        on_trial(result)
                    continue
                trajectory = None if fresh else store.load_trajectory(gen_key)
                if trajectory is None:
                    try:
                        trajectory = generate(spec, settings)
                    except TrialError as error:
                        result = error_trial(spec, error, run_id=run_id, gen_key=gen_key)
                        store.save_result(result)
                        if on_trial:
                            on_trial(result)
                        continue
                    except ProviderError as exc:
                        result = error_trial(
                            spec,
                            TrialError("provider", str(exc)),
                            run_id=run_id,
                            gen_key=gen_key,
                        )
                        store.save_result(result)
                        if on_trial:
                            on_trial(result)
                        continue
                    except Exception as exc:
                        result = error_trial(
                            spec,
                            TrialError("harness", f"{type(exc).__name__}: {exc}"),
                            run_id=run_id,
                            gen_key=gen_key,
                        )
                        store.save_result(result)
                        if on_trial:
                            on_trial(result)
                        continue
                    store.save_trajectory(gen_key, trajectory)

                result = score_trial(
                    task, trajectory, run_id=run_id, gen_key=gen_key, settings=settings
                )
                store.save_result(result)
                if on_trial:
                    on_trial(result)
    return run_id


def rescore(
    settings: Settings,
    *,
    trial_ids: list[str] | None = None,
    run_id: str | None = None,
    store: Store | None = None,
    on_trial=None,
) -> str:
    """Re-score recorded trajectories with the current checks. No model calls."""
    from crucible.tasks.registry import Registry

    store = store or Store(settings)
    registry = Registry(settings.tasks_dir)
    source_run = run_id or store.latest_run_id()
    if source_run is None:
        raise TrialError("harness", "no runs to re-score")

    if trial_ids:
        loaded = [store.load_result(trial_id) for trial_id in trial_ids]
        results: list[dict] = [
            result
            for result in loaded
            if result is not None
            and (run_id is None or result.get("run_id") == run_id)
        ]
    else:
        results = store.results_for_run(source_run)
    if not results:
        raise TrialError("harness", f"no recorded results for run {source_run!r}")

    # Validate every dependency before writing anything for the new run, so a
    # missing task or trajectory cannot leave a half-populated rescore run.
    prepared: list[tuple[dict, dict | None, Task | None]] = []
    for result in results:
        trajectory = result.get("trajectory") or store.load_trajectory(result["gen_key"])
        if trajectory is None and result.get("status") != "error":
            raise TrialError("harness", f"trajectory missing for trial {result['trial_id']}")
        task = None if trajectory is None else registry.by_id(result["task_id"])
        prepared.append((result, trajectory, task))

    new_run = new_run_id()
    store.create_run(
        new_run,
        suite=results[0]["suite"],
        agents=sorted({result["agent"] for result in results}),
        backend=results[0]["backend"],
        meta={"rescore_of": source_run, "model": results[0].get("model")},
    )
    for result, trajectory, task in prepared:
        if trajectory is None or task is None:
            carried = dict(result)
            carried["run_id"] = new_run
            carried["trial_id"] = short_hash(
                sha256_json(
                    {
                        "gen_key": result["gen_key"],
                        "error_kind": result.get("error", {}).get("kind", "harness"),
                        "step": int(result.get("steps", 0)),
                        "run_id": new_run,
                    }
                ),
                16,
            )
            store.save_result(carried)
            if on_trial:
                on_trial(carried)
            continue
        rescored = score_trial(
            task,
            trajectory,
            run_id=new_run,
            gen_key=result["gen_key"],
            settings=settings,
        )
        store.save_result(rescored)
        if on_trial:
            on_trial(rescored)
    return new_run
