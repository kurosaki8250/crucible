# Changelog

## v1.0.0 — 2026-12-11

First stable cut of the v1 scope (milestones 1–3). This is the code that was
tagged `v0.1.0`, plus the review fixes below.

### Fixed

- **Retries no longer duplicate the observation.** `ReActAgent.act` builds the
  request without mutating the conversation and only commits the observation and
  assistant reply after the backend succeeds. A `ProviderError` retry now sends
  exactly the same prompt as the first attempt.
- **Cache keys use the agent's declared identity.** `agent_identity()` supplies
  name, version, config and memory hash without constructing a backend, so a
  cached run still works without an API key and a future memory-bearing agent
  cannot silently reuse a stale trajectory.
- **Paired comparisons are weighted.** The overlap test now uses the same task
  weights as the suite score.
- **Docs match the CLI.** `replay` is documented as re-scoring one recorded
  trial, and `score` as re-scoring a run, with no model calls. Corrected the
  result path and the `--fresh` overwrite behaviour.

### Changed

- Version bumped to `1.0.0` in `pyproject.toml` and `crucible/__init__.py`.
- `SPEC.md` and `README.md` now describe v1 rather than v0.1.
- Added regression tests for retry duplication, agent-memory cache keys,
  partial usage on provider errors, weighted paired differences, JSON/seed
  parsing and report rendering. The suite is now 53 offline tests and still
  runs in about four seconds.

## v0.1.0 — 2026-12-08

Initial public cut: milestones 1–3.

- YAML task schema, loader, pure checks, 10 vend tasks.
- Deterministic offline backend, scripted solution (10/10) and do-nothing
  control (0/10).
- Two-stage generate/score runner with content-addressed cache and SQLite index.
- ReAct agent, OpenAI and Ollama backends, cost and latency capture.
- Markdown report with cluster-bootstrap 95% intervals.
- 41 offline tests, ~4s.

Known limits at this tag: OpenAI/Ollama paths were untested against live APIs,
one environment (`vend`), and the LLM judge was inert by design.
