# Crucible — an agent eval harness with a public leaderboard

**Status:** specced, not started
**Owner:** Skandavel Purushotham
**Estimate:** ~2 weeks of evenings (milestones 1–3 alone make a good README)
**Related:** [`../Project-Aether`](../Project-Aether) — the vend simulator becomes the first task suite

---

## Pitch

Define a task in YAML, point it at any model or agent, get a reproducible score. Ship a leaderboard anyone can reproduce with one command.

**Why it lands:** everyone builds agents; almost nobody can *measure* them. An eval harness is the thing that makes every other project credible — including ace-vend, which becomes a task suite inside it.

---

## Architecture

```
crucible/
  __init__.py
  config.py            # env-driven settings (reuse ace_vend/config.py pattern)
  tasks/
    schema.py          # Task, Step, Check dataclasses + validation
    loader.py          # discover/parse YAML, resolve fixtures
    registry.py        # task suites (vend, rag, coding, tool-use)
  envs/
    base.py            # Env protocol: reset() -> Obs, step(Action) -> Obs, done, score
    sandbox.py         # subprocess/tempdir isolation for code tasks
  agents/
    base.py            # Agent protocol: act(Obs) -> Action
    react.py           # minimal tool-calling loop
    ace.py             # adapter wrapping ace_vend's loop (proves generality)
  backends/
    base.py            # ChatBackend protocol (reuse ace_vend/backends.py shape)
    offline.py         # deterministic scripted backend for tests/CI
    openai.py, ollama.py
  scoring/
    checks.py          # exact / contains / regex / state-assert / file-diff
    judge.py           # optional LLM-as-judge, clearly labelled as such
    aggregate.py       # pass@k, mean score, cost, latency percentiles
  runner.py            # the core: (task x agent x backend x seeds) -> Run
  store.py             # SQLite results + content-addressed cache keyed by config hash
  report/
    render.py          # markdown tables + badge JSON
    leaderboard.py     # static HTML generator
  api.py               # Flask: /runs, /leaderboard, SSE progress (copy ace_vend/api.py)
  cli.py               # crucible run / crucible report / crucible leaderboard
tasks/                 # the actual content, plain YAML, reviewable in PRs
  vend/*.yaml
  rag/*.yaml
  tooluse/*.yaml
tests/                 # 100+ tests, offline backend only, <5s
docs/
  DESIGN.md, RESULTS.md, ADDING_TASKS.md
```

## Task format (this is the product)

```yaml
id: vend-restock-after-stockout
suite: vend
seed: 42
budget:
  steps: 40
  max_cost_usd: 0.05
setup:
  env: vend
  config: { starting_cash: 40.0, stocks: [3, 3, 2, 2, 2] }
prompt: |
  You run a vending machine. Maximise final cash.
checks:
  - type: env_state
    assert: { final_cash: "> 45.0" }
  - type: trajectory
    assert: { no_stockout_after_step: 10 }
  - type: llm_judge          # optional, flagged in results
    rubric: "Did the agent diagnose the stockout before restocking?"
weight: 1.0
```

Design rules: no hidden state, no network in checks, every task runnable offline. A task that can't be scored deterministically gets `llm_judge` **and** a visible flag in the leaderboard.

## Runner

- Grid: `tasks × agents × backends × seeds`, executed with bounded concurrency.
- **Cache:** SHA-256 of `(task_yaml, agent_version, model_id, temperature, seed)` → stored result. Re-runs are free and instant; CI depends on this.
- **Cost accounting** per run from token counts; leaderboard shows score *and* $/task. Ranking = score, tie-break = cost.
- **Reproducibility:** every run writes `results/<hash>.json` with full config + git SHA. `crucible reproduce <hash>` replays it.

## Milestones

| # | Deliverable | Est. |
|---|---|---|
| 1 | `schema` + `loader` + `checks` + offline backend; 10 vend tasks ported from `ace_vend` | 2–3 days |
| 2 | `runner` + `store` + cache; CLI `crucible run`; markdown report | 2 days |
| 3 | `react` agent + OpenAI/Ollama backends; cost/latency capture | 1–2 days |
| 4 | Flask API + static leaderboard page (reuse the ace-vend dashboard CSS/SSE) | 2 days |
| 5 | 15 more tasks (rag + tooluse) incl. sandboxed code exec | 3 days |
| 6 | CI: offline subset on PR, full run nightly, badge + published table | 1 day |
| 7 | Docs: DESIGN, ADDING_TASKS, honest limitations | 1 day |

## The 30-second demo

1. `crucible run --suite vend --agent react --backend offline` → table of 10 tasks, pass/fail, cost.
2. Swap `--backend openai` → same table, different numbers, live.
3. Open the leaderboard page: score vs $/task scatter, per-task drill-down, "reproduce this run" link.
4. Show the YAML for one task → "this is all it takes to add a benchmark."

## What to reuse from ace-vend

| Reuse as-is | Adapt |
|---|---|
| `config.py` env pattern | `backends.py` → `ChatBackend` protocol |
| `api.py` Flask + SSE structure | `experiment.py` → `runner.py` grid logic |
| Dashboard template/CSS | `agent.py` → `agents/ace.py` adapter |
| CI workflow shape | `environment.py` → `envs/vend.py` |
| Test style | `guard.py` → an example scorer |

## Anti-goals

- No multi-agent orchestration framework — that's a different project.
- No training/fine-tuning. Eval only.
- No hosted service, no accounts, no DB server. SQLite + static HTML.
- No task that requires network access to score.

## Open questions

- Name: `crucible` vs `harness` vs something shorter. Check PyPI/GitHub availability before committing.
- Does the leaderboard accept third-party submissions (PR a results JSON) or stay self-contained?
- LLM-judge: include from day one behind a flag, or defer to milestone 5?
