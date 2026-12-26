from dataclasses import replace

from crucible.agents.react import ReActAgent
from crucible.backends.base import Completion, ProviderError
from crucible.backends.offline import OfflineBackend
from crucible.runner import (
    TrialSpec,
    _act_with_retries,
    generation_key,
    rescore,
    run_grid,
)
from crucible.store import Store
from crucible.tasks.schema import Check


def _count_calls(monkeypatch):
    calls = {"n": 0}
    original = OfflineBackend.complete

    def counted(self, messages, **kwargs):
        calls["n"] += 1
        return original(self, messages, **kwargs)

    monkeypatch.setattr(OfflineBackend, "complete", counted)
    return calls


def test_second_run_reuses_cached_trajectories(settings, vend_tasks, monkeypatch):
    calls = _count_calls(monkeypatch)
    tasks = vend_tasks[:2]
    run_grid(settings, tasks, agents=["react"], backend="offline", seeds=[0, 1])
    first = calls["n"]
    assert first > 0

    run_grid(settings, tasks, agents=["react"], backend="offline", seeds=[0, 1])
    assert calls["n"] == first, "a cached run must make no model calls"


def test_changing_a_check_does_not_regenerate(settings, vend_tasks, monkeypatch):
    calls = _count_calls(monkeypatch)
    task = vend_tasks[0]
    run_grid(settings, [task], agents=["react"], backend="offline", seeds=[0])
    first = calls["n"]

    edited = replace(
        task,
        checks=(
            Check(
                type="env_state",
                assert_={"metric": "final_cash", "op": ">", "value": 0.0},
            ),
        ),
    )
    run_id = run_grid(settings, [edited], agents=["react"], backend="offline", seeds=[0])
    assert calls["n"] == first
    results = Store(settings).results_for_run(run_id)
    assert results and all(r["passed"] for r in results)


def test_rescore_makes_no_model_calls(settings, vend_tasks, monkeypatch):
    calls = _count_calls(monkeypatch)
    original_run = run_grid(
        settings, vend_tasks[:2], agents=["react"], backend="offline", seeds=[0]
    )
    calls["n"] = 0

    rescored = rescore(settings, run_id=original_run)
    assert calls["n"] == 0
    results = Store(settings).results_for_run(rescored)
    assert len(results) == 2
    assert all(r["passed"] for r in results)
    assert all(r["trajectory"]["steps"] for r in results)


def test_do_nothing_agent_fails_every_task(settings, vend_tasks):
    run_id = run_grid(settings, vend_tasks, agents=["do-nothing"], backend="offline", seeds=[0])
    results = Store(settings).results_for_run(run_id)
    assert len(results) == len(vend_tasks)
    assert all(not result["passed"] for result in results)


def test_provider_errors_are_recorded_not_scored(settings, vend_tasks, monkeypatch):
    class BrokenBackend:
        name = "offline"
        model = "broken"

        def complete(self, messages, **kwargs):
            raise ProviderError("boom")

    monkeypatch.setattr(
        "crucible.runner._build_backend", lambda name, model: BrokenBackend()
    )
    fast = replace(settings, max_retries=0)
    run_id = run_grid(fast, vend_tasks[:1], agents=["react"], backend="offline", seeds=[0])
    results = Store(fast).results_for_run(run_id)
    assert len(results) == 1
    result = results[0]
    assert result["status"] == "error"
    assert result["error"]["kind"] == "provider"
    assert "boom" in result["error"]["message"]
    assert result["passed"] is False

    # Re-scoring keeps the error separate; it does not invent a score for it.
    rescored = rescore(fast, run_id=run_id)
    carried = Store(fast).results_for_run(rescored)
    assert len(carried) == 1
    assert carried[0]["status"] == "error"


def test_provider_error_keeps_partial_usage(settings, vend_tasks, monkeypatch):
    class HalfBackend:
        name = "openai"
        model = "gpt-4o-mini"

        def __init__(self):
            self.calls = 0

        def complete(self, messages, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return Completion(
                    text='{"action": "refuse", "args": {"reason": "x"}}',
                    prompt_tokens=10,
                    completion_tokens=5,
                    latency_s=0.01,
                )
            raise ProviderError("boom")

    monkeypatch.setattr(
        "crucible.runner._build_backend", lambda name, model: HalfBackend()
    )
    fast = replace(settings, max_retries=0)
    run_id = run_grid(
        fast,
        vend_tasks[:1],
        agents=["react"],
        backend="openai",
        model="gpt-4o-mini",
        seeds=[0],
    )
    result = Store(fast).results_for_run(run_id)[0]
    assert result["status"] == "error"
    assert result["cost_usd"] > 0
    assert result["tokens"]["prompt"] == 10
    assert result["tokens"]["completion"] == 5
    assert result["steps"] == 1


def test_result_is_self_contained(settings, vend_tasks):
    run_id = run_grid(settings, vend_tasks[:1], agents=["react"], backend="offline", seeds=[0])
    result = Store(settings).results_for_run(run_id)[0]
    assert result["trajectory"]["final_state"]["final_cash"] > 0
    assert result["trajectory"]["steps"][0]["action"]["action"]
    assert result["gen_key"] in Store(settings).trajectory_path(result["gen_key"]).name


def test_retry_does_not_duplicate_the_observation(settings):
    class FlakyBackend:
        name = "offline"
        model = "flaky"

        def __init__(self):
            self.attempts = 0
            self.seen: list[list[dict]] = []

        def complete(self, messages, **kwargs):
            self.attempts += 1
            self.seen.append(messages)
            if self.attempts == 1:
                raise ProviderError("transient")
            return Completion(text='{"action": "refuse", "args": {"reason": "x"}}')

    backend = FlakyBackend()
    agent = ReActAgent(backend)
    agent.start("prompt", 0)
    observation = {"step": 0, "cash": 40.0, "products": []}

    _act_with_retries(agent, observation, settings)

    assert backend.attempts == 2
    for messages in backend.seen:
        observations = [
            message
            for message in messages
            if message["role"] == "user" and "products" in message["content"]
        ]
        assert len(observations) == 1, "a retry must not append the observation twice"
    assert [message["role"] for message in agent._messages] == [
        "system",
        "user",
        "user",
        "assistant",
    ]


def test_generation_key_tracks_agent_memory(monkeypatch, vend_tasks):
    spec = TrialSpec(
        task=vend_tasks[0],
        agent="react",
        backend="offline",
        model="offline-reference",
        seed=0,
    )
    base = generation_key(spec)

    monkeypatch.setattr(
        "crucible.runner.agent_identity",
        lambda *args, **kwargs: {
            "name": "react",
            "version": "1.0.0",
            "config": {
                "temperature": 0.0,
                "max_tokens": 200,
                "backend": "offline",
                "model": "offline-reference",
            },
            "memory_hash": "frozen-memory-v1",
        },
    )
    assert generation_key(spec) != base
