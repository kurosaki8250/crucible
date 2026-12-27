# Changelog

## v1.1.1 — 2026-12-27

Small follow-up release closing the last two Crucible items from
`github-project-fixes.md` (P2.1 and the optional P2.4 backend coverage):

- **Result-level git provenance (P2.1).** Both `score_trial` and `error_trial`
  now embed `"git": _git_state()` (SHA + dirty flag) in each result JSON, so
  the README claim is literally true and every result is self-contained.
  Outside a git checkout, `_git_state()` returns `{"sha": null, "dirty": null}`
  instead of a misleading `dirty: false`.
- **Ollama mocked HTTP test (P2.4).** Verifies `/api/chat` payload, options,
  remaining-deadline timeout clamp, token/model capture, and fatal 404
  classification without a live Ollama server.
- 2 new tests (81 offline tests total); README/SPEC/version bumped to 1.1.1.

## v1.1.0 — 2026-12-27

Phase 0 correctness, packaging and CI hardening. No benchmark semantics changed
beyond fixing statistical and validation bugs; all 10 vend tasks still pass with
the offline reference policy and fail with `do-nothing`.

### Fixed

- **Wheel installs now work outside the repo.** `tasks/vend/*.yaml` are bundled
  as package data and suite discovery ignores `__pycache__`/hidden directories.
- **NaN/Infinity poisoning blocked everywhere.** Task schema, strict JSON
  parsing, vend config and `set_price` reject non-finite numbers. `max_stockouts`
  is non-negative; unknown top-level/check keys, path-traversal suite names and
  unknown env names are rejected at load time.
- **Hard timeouts and remaining-deadline HTTP timeouts.** `_act_with_retries`
  passes remaining budget to backends, clamps socket timeouts, sets `timed_out`
  after the loop, and caps `--seeds` at 1000.
- **Cache invalidation and determinism.** `ReActAgent.identity()` now hashes the
  agent module source (covering `SYSTEM_PROMPT` and parsing changes).
  `error_trial` IDs no longer hash error message strings. Trajectory and result
  JSON are written atomically, and results embed `trajectory_sha256`,
  `provider_model`, `pricing` and `parse_failures`.
- **Statistical honesty.** 95% intervals use a hierarchical bootstrap with
  Jeffreys-smoothed seed resampling so small all-pass/all-fail samples no longer
  produce zero-width CIs. Paired comparisons are always shown as top − other;
  reports show error coverage, error spend and unpriced-model warnings.
- **Simulator semantics.** `report` only increments `complaints_handled` on
  complaint requests; `dispense` honours discounts only on discount requests;
  prices, capacities, popularity, starting cash and demand multiplier are
  validated; `VendEnv.version` bumped to `vend-3`.
- **Other fixes.** OpenAI reasoning models (`o1`/`o3`/`o4`/`gpt-5`) use
  `max_completion_tokens` without `temperature`; 4xx errors other than 408/429
  are fatal and not retried; `rescore --run` respects `--run` when trial ids are
  given and validates all inputs before writing; SQLite connections close
  explicitly with WAL mode; conversation history is bounded; invalid actions
  are counted as parse failures; `setup.env` errors are recorded as harness
  error trials instead of crashing.

### Added

- Configurable `CRUCIBLE_MODEL_PRICES` (JSON string or path) and
  `CRUCIBLE_UNKNOWN_MODEL_PRICE=error` fail-closed pricing.
- MIT `LICENSE`, `[project.urls]`/classifiers, and GitHub Actions CI across
  Python 3.10–3.13 (ruff, mypy, pytest, wheel task-data check, non-editable
  install smoke test).
- 26 regression tests in `tests/test_hardening.py` (79 offline tests total).
- Removed the stale `SPEC.v0.md` duplicate spec.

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
