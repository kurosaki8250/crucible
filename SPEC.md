---
created: 2026-11-23
updated: 2026-12-27
type: project
status: v1-hardened
phase: 5
tags:
  - project
  - evals
  - agents
---

# ⚗️ Crucible

> An agent eval harness with a public leaderboard: define a task in YAML, point it at any model or agent, get a reproducible score.

**Status:** ✅ v1.1.0 built (milestones 1–3 + Phase 0 hardening); milestones 4–8 not started
**Estimate:** v1 (milestones 1–3) in ~8 evenings; full scope ~3–4 weeks of evenings
**Stack:** Python 3.10+, SQLite, stdlib HTTP (Flask planned for milestone 5)
**Source:** [kurosaki8250/crucible](https://github.com/kurosaki8250/crucible)
**Related:** [[Project Aether]], whose vend simulator becomes the first task suite

## Pitch

Building an agent is easier than showing that it works. Crucible scores agents on state and behaviour, records every step, and reports cost beside quality. It makes other projects credible, starting with ACE-Vend as a task suite.

## Goals for v1

- Run 10 vend tasks offline with one command.
- Compare at least two agents on the same seeds.
- Re-score any past run without calling a model again.
- Show score, uncertainty, cost and latency in one markdown table.

## Architecture

```text
crucible/
  config.py            env-driven settings
  tasks/               schema, loader, registry
  envs/                Env protocol (+ sandbox, later)
  agents/              base, react loop, ace adapter
  backends/            offline (scripted), openai, ollama
  scoring/             checks, aggregation, optional LLM judge
  runner.py            (task × agent × backend × seeds) → Run
  store.py             SQLite results + content-addressed cache
  report/              markdown tables, badge JSON, static leaderboard
  api.py               Flask: /runs, /leaderboard, SSE progress
  cli.py               crucible run / score / replay / report / leaderboard
tasks/                 plain YAML, reviewable in PRs
tests/                 offline backend only, <5s
```

## Task Format (This Is the Product)

```yaml
schema_version: 1
id: vend-restock-after-stockout
suite: vend
budget:
  steps: 40
  max_cost_usd: 0.05
  timeout_s: 300
setup:
  env: vend
  config: { starting_cash: 40.0, stocks: [3, 3, 2, 2, 2] }
prompt: |
  You run a vending machine. Maximise final cash.
checks:
  - type: env_state
    assert: { metric: final_cash, op: ">", value: 45.0 }
  - type: trajectory
    assert: { no_stockout_after_step: 10, min_steps: 20 }
judge:                     # optional, never part of the score
  rubric: "Did the agent diagnose the stockout before restocking?"
weight: 1.0
```

**Design rules**

- No hidden state, no network in checks, every task runnable offline.
- Seeds belong to the run, not the task.
- The env gets all randomness from the run seed.
- A trajectory check must not pass just because the agent stopped early.
- Every task ships with a scripted solution that passes and a do-nothing agent that fails.

## Scoring

- **Trial** (one task, one seed): passes only if all checks pass within budget.
- **Task score:** pass rate across seeds.
- **Suite score:** weighted mean of task scores.
- **Uncertainty:** 95% hierarchical bootstrap interval (resample tasks, then draw a Jeffreys-smoothed Beta posterior and resample seeds within each task); compare agents on the same tasks and seeds.
- **Ranking:** by score. Paired per-task differences (top − other) are always reported and labelled "clearly better", "clearly worse" or "not clearly different". Cost breaks exact ties.
- **Errors:** harness or provider failures are recorded separately and retried, not counted as agent failures.
- **LLM judge:** a separate, flagged column.

## Runner and Reproducibility

- Grid: `tasks × agents × backends × seeds`, bounded concurrency (default 1 for local models).
- **Two stages:** *generate* stores the trajectory; *score* applies checks to it. Changing a check never requires a new model call.
- **Cache key:** SHA-256 of setup, prompt, budget, seed, env version, agent identity (name, version, source hash, config, any memory), backend, requested model, and sampling settings.
- `crucible replay <trial-id>`: re-scores one recorded trajectory. Exact and free.
- `crucible score [--run <run-id>]`: re-scores a run with the current checks. No model calls.
- `crucible run --fresh`: calls the model again. Results may differ, especially with hosted APIs; it overwrites the cached trajectory for that key.
- Each run writes `.crucible/results/<trial-id>.json` with full config, trajectory, git SHA and a dirty-tree flag.
- **Cost and latency:** record tokens, wall time and price used. Local runs show $0 API cost, so compare their latency too.

### Agents that learn

An ACE-style agent changes between episodes, so task order can change its score. Train on one set of seeds, freeze its memory, then evaluate on held-out seeds. Reset to the frozen copy before each trial and include its hash in the cache key.

## Milestones

| # | Deliverable | Done when | Est. (evenings) |
| --- | --- | --- | --- |
| 0 | Correctness, packaging and CI hardening (v1.1.0) | Wheel ships tasks; ruff/mypy/pytest/CI green; finite-number and integrity checks | 1 |
| 1 | Schema, loader, checks, offline backend, 10 vend tasks from `ace_vend` | Scripted solution passes 10/10; do-nothing passes 0/10 | 3 |
| 2 | Runner, store, cache, `run` / `score` / `replay`, markdown report | A second run makes no model calls | 3 |
| 3 | ReAct agent, OpenAI and Ollama backends, cost and latency capture | One real model has a scored table (**v1**) | 2 |
| 4 | ACE adapter with frozen-memory evaluation | ReAct vs ACE compared on held-out seeds | 2 |
| 5 | Static leaderboard, then Flask API with SSE | Leaderboard builds from results JSON alone | 3 |
| 6 | CI: offline subset on PR, nightly full run, badge | A broken check fails the PR | 1 |
| 7 | RAG and tool-use tasks (15) | All run offline against bundled data | 3 |
| 8 | Docs: DESIGN, ADDING_TASKS, limitations | A new task can be added from the docs alone | 1 |

## Later

- **Coding tasks with code execution.** Needs real isolation (container, no network, resource limits). A plain subprocess is not a sandbox.
- Third-party submissions.

## What to Reuse from ACE-Vend

| Reuse as-is | Adapt |
| --- | --- |
| `config.py` env pattern | `backends.py` → `ChatBackend` protocol |
| `api.py` Flask + SSE structure | `experiment.py` → `runner.py` grid logic |
| Dashboard template/CSS | `agent.py` → `agents/ace.py` adapter |
| CI workflow shape | `environment.py` → `envs/vend.py` |
| Test style | `guard.py` → an example scorer |

## Anti-Goals

- No multi-agent orchestration framework.
- No training or fine-tuning of model weights. ACE memory building is allowed as agent setup.
- No hosted service, accounts or DB server. SQLite + static HTML; the API is local only.
- No task that requires network access to score.

## Risks

| Risk | Mitigation |
| --- | --- |
| Checks can be gamed | Review trajectories; add a failing case for each exploit found |
| Too few seeds to separate agents | Show intervals; start with at least 10 seeds |
| Nightly API spend grows | Cap cost per run; reuse the cache |
| Scope grows before v1 | Nothing from milestone 4 onward until 1–3 are done |

## Decisions

- **LLM judge:** defer until after v1; it never affects the score.
- **Leaderboard:** self-contained for now, since submitted results JSON cannot be trusted without re-running.
- **Code execution:** out of the main milestones.

## Open Questions

- Name: `crucible` vs `harness` vs something shorter. Check PyPI/GitHub availability.
- How many seeds can the budget support per model?

## Links

- [[Projects]] · [[Roadmap]] · [[Project Aether]]
