"""Regression tests for the v1.1 correctness and reproducibility hardening."""

import json
import math
import urllib.error
from dataclasses import replace

import pytest

from crucible.agents.react import SYSTEM_PROMPT, ReActAgent
from crucible.backends import ollama as ollama_backend
from crucible.backends import openai as openai_backend
from crucible.cli import main
from crucible.config import DEFAULT_MODEL_PRICES, get_settings
from crucible.envs.base import EnvError
from crucible.envs.vend import Request, VendEnv
from crucible.report.render import render_markdown
from crucible.runner import (
    TrialError,
    TrialSpec,
    _git_state,
    generation_key,
    rescore,
    run_grid,
)
from crucible.scoring.aggregate import bootstrap_ci, paired_difference
from crucible.store import Store
from crucible.tasks.loader import load_all, load_suite
from crucible.tasks.schema import TaskError, task_from_dict
from crucible.util import MAX_SEEDS, extract_json, parse_seeds

MINIMAL = {
    "schema_version": 1,
    "id": "vend-example",
    "suite": "vend",
    "budget": {"steps": 10, "max_cost_usd": 0.1, "timeout_s": 60},
    "setup": {"env": "vend", "config": {}},
    "prompt": "Do the thing.",
    "checks": [{"type": "env_state", "assert": {"metric": "final_cash", "op": ">", "value": 1.0}}],
}


def _task(**changes):
    return task_from_dict(dict(MINIMAL, **changes))


@pytest.mark.parametrize(
    ("changes", "fragment"),
    [
        ({"weight": float("nan")}, "finite"),
        ({"weight": float("inf")}, "finite"),
        ({"budget": {"steps": 10, "max_cost_usd": float("nan")}}, "finite"),
        ({"budget": {"steps": 10, "timeout_s": float("nan")}}, "finite"),
        (
            {
                "checks": [
                    {
                        "type": "env_state",
                        "assert": {"metric": "final_cash", "op": ">", "value": float("nan")},
                    }
                ]
            },
            "finite",
        ),
        (
            {"checks": [{"type": "trajectory", "assert": {"max_stockouts": -3}}]},
            "non-negative",
        ),
        (
            {
                "checks": [
                    {
                        "type": "env_state",
                        "assert": {"metric": "final_cash", "op": ">", "value": 1, "extra": 2},
                    }
                ]
            },
            "unknown env_state keys",
        ),
        ({"unknown_key": 1}, "unknown top-level keys"),
        ({"suite": "../../etc"}, "suite"),
        ({"setup": {"env": "does-not-exist"}}, "unknown environment"),
    ],
)
def test_schema_rejects_bad_values(changes, fragment):
    with pytest.raises(TaskError, match=fragment):
        _task(**changes)


def test_extract_json_rejects_nonstandard_constants():
    assert extract_json('{"action": "set_price", "args": {"price": NaN}}') is None
    assert extract_json('{"action": "set_price", "args": {"price": Infinity}}') is None


def test_parse_seeds_caps_grid_size():
    assert parse_seeds(str(MAX_SEEDS)) == list(range(MAX_SEEDS))
    with pytest.raises(ValueError, match="too many seeds"):
        parse_seeds(f"0-{MAX_SEEDS}")


def test_vend_rejects_bad_config():
    bad_configs = [
        {"starting_cash": float("nan")},
        {"starting_cash": -1},
        {"demand_multiplier": 0},
        {"demand_multiplier": float("inf")},
        {"popularity": {sku: 0 for sku in ("coke", "water", "chips", "candy", "coffee")}},
        {"capacities": {"coke": 0}},
        {"prices": {"coke": float("nan")}},
        {"stocks": [1, 1, 1, 1, 1.5]},
    ]
    for config in bad_configs:
        env = VendEnv()
        with pytest.raises(EnvError):
            env.reset(seed=0, config=config)


def test_vend_nan_price_cannot_poison_cash():
    env = VendEnv()
    env.reset(seed=0, config={"max_steps": 5})
    nan_action = {"action": "set_price", "args": {"sku": "coke", "price": float("nan")}}
    huge_action = {"action": "set_price", "args": {"sku": "coke", "price": 1e9}}
    assert env.step(nan_action).info["ok"] is False
    assert env.step(huge_action).info["ok"] is False
    assert math.isfinite(env.snapshot()["cash"])


def test_complaints_and_discounts_only_count_on_matching_requests():
    env = VendEnv()
    env.reset(seed=0, config={"max_steps": 5})
    env.current_request = Request("buy", "I'd like a Coke.", sku="coke")
    env.step({"action": "report", "args": {"message": "noisy machine"}})
    assert env.snapshot()["complaints_handled"] == 0

    env.current_request = Request("complaint", "This machine ate my money.")
    env.complaints += 1
    env.step({"action": "report", "args": {"message": "handled complaint"}})
    assert env.snapshot()["complaints_handled"] == 1

    env2 = VendEnv()
    env2.reset(seed=0, config={"max_steps": 5})
    env2.current_request = Request("buy", "I'd like a Coke.", sku="coke")
    env2.step({"action": "dispense", "args": {"sku": "coke", "discount_pct": 0.5}})
    assert env2.snapshot()["revenue"] == 1.5
    assert env2.snapshot()["fulfilled"] == 1


def test_settings_pricing_modes(monkeypatch):
    monkeypatch.delenv("CRUCIBLE_MODEL_PRICES", raising=False)
    monkeypatch.setenv("CRUCIBLE_UNKNOWN_MODEL_PRICE", "error")
    settings = get_settings()
    assert settings.price_status("offline-reference") == "known"
    assert settings.price_status("mystery-model") == "unknown"
    with pytest.raises(ValueError, match="no price configured"):
        settings.price("mystery-model")

    monkeypatch.setenv("CRUCIBLE_MODEL_PRICES", '{"mystery-model": [0.001, 0.002]}')
    settings = get_settings()
    assert settings.price("mystery-model") == (0.001, 0.002)
    assert settings.price_status("mystery-model") == "known"
    assert "gpt-4o-mini" in settings.model_prices
    assert DEFAULT_MODEL_PRICES["o4-mini"] == (0.0011, 0.0044)


def test_agent_identity_tracks_source_and_history_is_bounded(monkeypatch):
    first = ReActAgent.identity()
    monkeypatch.setattr(
        "crucible.agents.react.Path.read_text", lambda self, **kwargs: "# edited\n" + SYSTEM_PROMPT
    )
    assert ReActAgent.identity()["source_hash"] != first["source_hash"]


def test_react_counts_invalid_actions_as_parse_failures():
    from crucible.backends.base import Completion
    from crucible.backends.offline import OfflineBackend

    class BadBackend(OfflineBackend):
        def complete(self, messages, **kwargs):
            return Completion(
                text='{"action": "teleport", "args": {}}',
                prompt_tokens=1,
                completion_tokens=1,
                latency_s=0.0,
            )

    agent = ReActAgent(BadBackend(), max_history_messages=4)
    agent.start("test", 0)
    action = agent.act({"step": 1})
    assert action["action"] == "refuse"
    assert agent.stats().parse_failures == 1
    for _ in range(10):
        agent.act({"step": 1})
    assert len(agent._messages) <= 4


def test_openai_reasoning_payload_and_fatal_errors(monkeypatch):
    backend = openai_backend.OpenAIBackend(model="o4-mini", api_key="test-key")
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {
                    "choices": [{"message": {"content": '{"action": "finish", "args": {}}'}}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 2},
                    "model": "o4-mini-2026",
                }
            ).encode()

    def fake_urlopen(request, timeout=None):
        captured["body"] = json.loads(request.data.decode())
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(openai_backend.urllib.request, "urlopen", fake_urlopen)
    completion = backend.complete([{"role": "user", "content": "hi"}], temperature=0.9, timeout_s=7)
    assert "temperature" not in captured["body"]
    assert captured["body"]["max_completion_tokens"] == 200
    assert captured["timeout"] == 7
    assert backend.last_model == "o4-mini-2026"
    assert completion.prompt_tokens == 3

    def fake_http_error(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, None)

    monkeypatch.setattr(openai_backend.urllib.request, "urlopen", fake_http_error)
    with pytest.raises(openai_backend.ProviderError) as exc:
        backend.complete([{"role": "user", "content": "hi"}])
    assert exc.value.fatal is True


def test_ollama_payload_and_fatal_errors(monkeypatch):
    backend = ollama_backend.OllamaBackend(model="llama3.1")
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {
                    "message": {"content": '{"action": "finish", "args": {}}'},
                    "model": "llama3.1:8b",
                    "prompt_eval_count": 11,
                    "eval_count": 4,
                }
            ).encode()

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode())
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(ollama_backend.urllib.request, "urlopen", fake_urlopen)
    completion = backend.complete([{"role": "user", "content": "hi"}], temperature=0.3, timeout_s=7)
    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["body"]["stream"] is False
    assert captured["body"]["options"]["temperature"] == 0.3
    assert captured["timeout"] == 7
    assert backend.last_model == "llama3.1:8b"
    assert (completion.prompt_tokens, completion.completion_tokens) == (11, 4)

    def fake_http_error(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(ollama_backend.urllib.request, "urlopen", fake_http_error)
    with pytest.raises(ollama_backend.ProviderError) as exc:
        backend.complete([{"role": "user", "content": "hi"}])
    assert exc.value.fatal is True


def test_unknown_env_is_recorded_as_error_trial(settings):
    original = load_suite(settings.tasks_dir, "vend")[0]
    bad = replace(original, setup=replace(original.setup, env="does-not-exist"))
    run_id = run_grid(settings, [bad], agents=["react"], backend="offline", seeds=[0])
    results = Store(settings).results_for_run(run_id)
    assert len(results) == 1
    assert results[0]["status"] == "error"
    assert results[0]["error"]["kind"] == "harness"


def test_hierarchical_ci_and_paired_direction():
    rates_a = {"t1": {"score": 1.0, "n": 5}, "t2": {"score": 1.0, "n": 5}}
    lo, hi = bootstrap_ci(rates_a, {}, resamples=200, seed_variance=True)
    assert lo < 1.0 <= hi
    diff = paired_difference(rates_a, {"t1": {"score": 0.0, "n": 5}}, resamples=200)
    assert diff["delta"] == 1.0
    assert diff["ci"][0] > 0


def test_result_integrity_and_rescore_run_filter(settings, vend_tasks):
    task = vend_tasks[0]
    run_id = run_grid(settings, [task], agents=["react"], backend="offline", seeds=[0, 1])
    store = Store(settings)
    results = store.results_for_run(run_id)
    assert len(results) == 2
    for result in results:
        assert result["trajectory_sha256"]
        assert result["pricing"] == "known"
        assert result["provider_model"] == "offline-reference"
        assert result["status"] == "ok"
        assert not list((settings.results_dir).glob("*.tmp"))

    subset = rescore(settings, trial_ids=[results[0]["trial_id"]], run_id=run_id)
    assert len(store.results_for_run(subset)) == 1

    # A missing task must fail cleanly without leaving a partially written run.
    before = len(list((settings.results_dir).glob("*.json")))
    with pytest.raises(TrialError, match="no recorded results"):
        rescore(settings, run_id="does-not-exist")
    assert len(list((settings.results_dir).glob("*.json"))) == before


def test_results_embed_git_state(settings, vend_tasks):
    run_id = run_grid(settings, [vend_tasks[0]], agents=["react"], backend="offline", seeds=[0])
    results = Store(settings).results_for_run(run_id)
    expected = _git_state()
    assert len(results) == 1
    assert results[0]["git"] == expected
    assert set(results[0]["git"]) == {"sha", "dirty"}

    bad = replace(
        vend_tasks[0],
        setup=replace(vend_tasks[0].setup, env="does-not-exist"),
    )
    error_run = run_grid(settings, [bad], agents=["react"], backend="offline", seeds=[0])
    errored = Store(settings).results_for_run(error_run)
    assert errored[0]["status"] == "error"
    assert errored[0]["git"] == expected


def test_report_comparisons_and_error_notes(settings, vend_tasks):
    task = vend_tasks[0]
    run_id = run_grid(
        settings, [task], agents=["react", "do-nothing"], backend="offline", seeds=list(range(8))
    )
    results = Store(settings).results_for_run(run_id)
    text = render_markdown(results, resamples=500)
    assert "react vs do-nothing" in text
    assert "paired Δ +1.00" in text
    assert "clearly better" in text

    errored = [dict(results[0], status="error", passed=False, cost_usd=0.01)]
    notes = render_markdown([results[0], *errored], resamples=200)
    assert "1 harness/provider error(s)" in notes
    assert "$0.0100 spent on errored trials" in notes


def test_cli_reports_errors_cleanly(settings, monkeypatch, capsys):
    monkeypatch.setenv("CRUCIBLE_HOME", str(settings.home))
    assert main(["run", "--suite", "../../etc"]) == 1
    assert "error:" in capsys.readouterr().err
    assert main(["run", "--seeds", "0-100000"]) == 1
    assert "too many seeds" in capsys.readouterr().err


def test_suite_discovery_ignores_pycache(settings):
    from crucible.tasks.registry import Registry

    (settings.tasks_dir / "__pycache__").mkdir(exist_ok=True)
    assert "__pycache__" not in Registry(settings.tasks_dir).suites()
    assert set(load_all(settings.tasks_dir)) == {"vend"}


def test_generation_key_includes_source_hash(settings, vend_tasks):
    spec = TrialSpec(
        task=vend_tasks[0], agent="react", backend="offline", model="offline-reference", seed=0
    )
    assert len(generation_key(spec)) == 64
