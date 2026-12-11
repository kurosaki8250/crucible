# ⚗️ Crucible

An agent eval harness: define a task in YAML, point it at any model or agent,
get a reproducible score.

This repository is **v1.0.0** — milestones 1–3 of [`SPEC.md`](SPEC.md). It runs
end to end offline, with a real ReAct loop, content-addressed caching and
two-stage generate/score. No API key is required to run the demo or the tests.
See [`CHANGELOG.md`](CHANGELOG.md) for the v1 changes and the v0.1 baseline.

```text
| Agent | Suite | Score | 95% CI        | Passed | Cost | Latency |
| ----- | ----- | ----- | ------------- | ------ | ---- | ------- |
| react | vend  | 100%  | 100.0%-100.0% | 50/50  | $0   | 0.00s   |
```

## Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# 10 vend tasks x 1 agent x 5 seeds, using the deterministic offline backend
.\.venv\Scripts\python.exe -m crucible run --seeds 0-4

# the negative control: stops on step 1, so every task must fail
.\.venv\Scripts\python.exe -m crucible run --agent do-nothing --seeds 0-0

# re-score the latest run from recorded trajectories; makes no model calls
.\.venv\Scripts\python.exe -m crucible score --latest

# replay one recorded trial: exact, free, and no model calls
.\.venv\Scripts\python.exe -m crucible replay <trial-id>

# render a report for any run
.\.venv\Scripts\python.exe -m crucible report --run <run-id> --out report.md
```

Add `crucible` to your PATH via the editable install, or keep using
`python -m crucible`.

### Real models

```powershell
$env:OPENAI_API_KEY = "..."
.\.venv\Scripts\python.exe -m crucible run --backend openai --model gpt-4o-mini --seeds 0-2

# local, free, and bounded to one worker by default
.\.venv\Scripts\python.exe -m crucible run --backend ollama --model llama3.1 --seeds 0-2
```

The OpenAI and Ollama clients are small stdlib HTTP calls. They are wired and
unit-importable but were not exercised against a live API in this repo; only the
offline path is covered by tests.

## What v1 includes

| Milestone | Status | What it means here |
| --- | --- | --- |
| 1. Schema, loader, checks, offline backend, 10 vend tasks | done | scripted solution passes 10/10; `do-nothing` passes 0/10 |
| 2. Runner, store, cache, `run`/`score`/`replay`, markdown report | done | a second identical run makes zero model calls |
| 3. ReAct agent, OpenAI and Ollama backends, cost and latency | done | one scored table with score, CI, cost and latency |

Not built yet, by design: the ACE adapter (milestone 4), leaderboard/API
(milestone 5), CI workflows (milestone 6), RAG/tool-use suites (milestone 7),
and the LLM judge (deferred; the rubric is recorded but never scored).

## Layout

```text
crucible/
  config.py            env-driven settings, model price table
  tasks/               schema, loader, registry
  envs/                Env protocol + vend simulator
  agents/              base, ReAct loop, do-nothing control
  backends/            offline reference policy, OpenAI, Ollama
  scoring/             checks, aggregation, judge placeholder
  runner.py            grid -> generate -> score
  store.py             SQLite index + content-addressed JSON
  report/              markdown table
  cli.py               run / score / replay / report
tasks/vend/            10 plain YAML tasks
tests/                 offline only, ~4s
scripts/              internal calibration helper
```

## Task format

```yaml
schema_version: 1
id: vend-restock-after-stockout
suite: vend
budget: { steps: 40, max_cost_usd: 0.05, timeout_s: 300 }
setup:
  env: vend
  config: { starting_cash: 40.0, stocks: [3, 3, 2, 2, 2] }
prompt: |
  You run a vending machine. Maximise final cash.
checks:
  - type: env_state
    assert: { metric: final_cash, op: ">", value: 50.0 }
  - type: trajectory
    assert: { no_stockout_after_step: 10, min_steps: 20 }
judge:                     # optional; recorded, never part of the score
  rubric: "Did the agent diagnose the stockout before restocking?"
weight: 1.0
```

Rules the implementation enforces:

- **Seeds belong to the run, not the task.** The runner owns the grid, and the
  env draws all of its randomness from the run seed.
- **Checks are pure.** They read a recorded trajectory and final state. No
  network, no hidden state, no model calls.
- **A trajectory check cannot pass by stopping early.** `min_steps` is evaluated
  against the recorded step count, and `finish` counts as a step.
- **LLM judges never affect the score.** The rubric is stored with the result,
  `status: not_run`, and called out in the report.
- **Every task has a scripted solution and a negative control.** The offline
  reference policy passes all ten; the `do-nothing` agent fails all ten.

### Adding a task

1. Copy a YAML file in `tasks/vend/`, change `id`, prompt, config and checks.
2. Run `python -m crucible run --tasks <id> --seeds 0-2`. The offline reference
   policy is the scripted solution; if it cannot pass, the task is either too
   hard for v1 or the thresholds are wrong.
3. Add the task id to nothing — the suite is discovered from the directory.

Metrics available to `env_state`: everything in `VendEnv.snapshot()`
(`final_cash`, `cash`, `revenue`, `spend`, `profit`, `units_sold`, `requests`,
`fulfilled`, `refused`, `unserved`, `stockouts`, `service_rate`, …).

## Reproducibility

The runner is two-stage:

1. **generate** — run the agent and store the full trajectory under
   `gen_key = SHA-256(schema, task id/suite/prompt/setup/budget, seed, env
   version, agent name/version/config/memory, backend, model, sampling)`.
2. **score** — apply the task's checks to that trajectory. No model client is
   constructed.

So editing a check re-scores for free (there is a test for exactly that), while
editing a prompt, config, agent identity or model regenerates. `--fresh`
bypasses the trajectory cache and overwrites the cached file for that key;
results already written keep their embedded copy, so re-scoring them is still
exact.

Results are written to `.crucible/results/<trial_id>.json` and embed their
trajectory, full check outcomes, budget status, cost/latency, and the run's git
SHA + dirty flag. SQLite (`.crucible/crucible.db`) is only an index.

**Bump `VendEnv.version` whenever simulator behaviour changes.** It is part of
the cache key; without a bump, old trajectories would be silently reused.

## Scoring

- A **trial** passes when every check passes and the budget is respected.
- A **task score** is the pass rate across seeds.
- A **suite score** is the weight-averaged task score.
- The **95% interval** is a cluster bootstrap over tasks (seeds within a task
  are not independent).
- **Ranking** is by score; cost breaks exact ties. When intervals overlap, the
  report computes a weighted paired per-task difference and labels the pair
  "clearly different" only if that interval excludes zero.

Harness/provider errors are recorded separately, retried up to
`Settings.max_retries`, and excluded from the score rather than counted as agent
failures.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Covers schema rejection, env determinism and accounting, check semantics, cache
and re-score behaviour, provider-error classification, and the
10-of-10 / 0-of-10 milestone gate.

## Known limitations

- One environment (`vend`) and one real agent loop (`react`). The env and
  backend protocols are in place for more.
- The cache key uses the *requested* model name, not the provider-reported
  snapshot. Fine for local/offline runs; tighten before comparing hosted models.
- OpenAI/Ollama paths are untested without credentials.
- The judge column is intentionally inert.
- No leaderboard, API or CI yet — those are milestones 5 and 6.
