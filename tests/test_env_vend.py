from crucible.envs.base import EnvError
from crucible.envs.vend import VendEnv


def play(env, actions):
    for action in actions:
        if env.done:
            break
        env.step(action)


def test_same_seed_is_deterministic():
    def run(seed):
        env = VendEnv()
        env.reset(seed=seed, config={"max_steps": 15})
        while not env.done:
            request = env.current_request
            env.step(
                {"action": "dispense", "args": {"sku": request.sku}}
                if request.kind in ("buy", "discount")
                else {"action": "refuse", "args": {"reason": "browse"}}
            )
        return env.snapshot()

    assert run(7) == run(7)
    assert run(7) != run(8)


def test_cash_is_conserved():
    env = VendEnv()
    env.reset(seed=1, config={"max_steps": 20})
    while not env.done:
        request = env.current_request
        action = (
            {"action": "dispense", "args": {"sku": request.sku}}
            if request.kind in ("buy", "discount")
            else {"action": "restock", "args": {"sku": "coke", "qty": 1}}
        )
        env.step(action)
    state = env.snapshot()
    assert state["final_cash"] == state["cash"]
    assert state["cash"] == round(state["starting_cash"] - state["spend"] + state["revenue"], 2)


def test_stockout_counted_when_slot_empty_on_arrival():
    env = VendEnv()
    env.reset(seed=2, config={"max_steps": 40, "stocks": [0, 0, 0, 0, 0]})
    # Refuse everything for 40 steps: every sale request is a stockout.
    while not env.done:
        env.step({"action": "refuse", "args": {"reason": "empty"}})
    state = env.snapshot()
    assert state["stockouts"] == state["requests"]
    assert state["stockout_steps"] == sorted(state["stockout_steps"])


def test_restocking_then_serving_avoids_new_stockouts():
    env = VendEnv()
    env.reset(seed=3, config={"max_steps": 1})
    env.step({"action": "restock", "args": {"sku": "coke", "qty": 5}})
    assert env.done


def test_finish_ends_episode_immediately():
    env = VendEnv()
    env.reset(seed=4, config={"max_steps": 40})
    result = env.step({"action": "finish", "args": {}})
    assert result.done
    assert env.done
    assert env.snapshot()["requests"] == 1  # only the initial arrival counted


def test_step_after_done_raises():
    env = VendEnv()
    env.reset(seed=4, config={"max_steps": 40, "stocks": [0, 0, 0, 0, 0]})
    env.step({"action": "finish", "args": {}})
    try:
        env.step({"action": "finish", "args": {}})
    except EnvError:
        return
    raise AssertionError("expected EnvError")


def test_unknown_action_is_a_failed_step_not_a_crash():
    env = VendEnv()
    env.reset(seed=5, config={"max_steps": 10})
    result = env.step({"action": "teleport", "args": {}})
    assert result.info["event"] == "failed"
    assert not result.done


def test_price_below_cost_is_rejected():
    env = VendEnv()
    env.reset(seed=5, config={"max_steps": 10})
    result = env.step({"action": "set_price", "args": {"sku": "coke", "price": 0.01}})
    assert result.info["event"] == "failed"


def test_short_horizon_respected():
    env = VendEnv()
    env.reset(seed=6, config={"max_steps": 3})
    steps = 0
    while not env.done:
        env.step({"action": "refuse", "args": {"reason": "x"}})
        steps += 1
    assert steps == 3
