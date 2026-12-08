from crucible.envs.vend import VendEnv
from crucible.backends.offline import reference_action

configs = {
    "default": {"max_steps": 40},
    "cold": {"max_steps": 40, "stocks": [0, 0, 0, 0, 0]},
    "lowcash": {"max_steps": 40, "stocks": [1, 1, 1, 1, 1], "starting_cash": 12.0},
    "coffee": {"max_steps": 40, "popularity": {"coffee": 9, "coke": 4, "water": 4}},
    "thin": {
        "max_steps": 40,
        "prices": {"coke": 1.05, "water": 0.6, "chips": 0.85, "candy": 0.75, "coffee": 1.5},
    },
    "nostock": {"max_steps": 40, "stocks": [2, 2, 2, 2, 2]},
    "demand": {"max_steps": 40, "demand_multiplier": 1.25},
    "short": {"max_steps": 30},
    "tight": {
        "max_steps": 40,
        "stocks": [2, 2, 2, 2, 2],
        "capacities": {"coke": 6, "water": 6, "chips": 5, "candy": 5, "coffee": 4},
    },
    "cold_rich": {"max_steps": 40, "stocks": [0, 0, 0, 0, 0], "starting_cash": 60.0},
    "empty_demand": {"max_steps": 40, "stocks": [0, 0, 0, 0, 0], "demand_multiplier": 1.2},
}

for target in (None, 6, 8):
    print(f"=== restock_target={target}")
    for name, cfg in configs.items():
        rows = []
        for seed in range(20):
            env = VendEnv()
            obs = env.reset(seed=seed, config=cfg)
            n = 0
            while not env.done and n < cfg["max_steps"]:
                result = env.step(reference_action(obs, restock_target=target))
                obs = result.observation
                n += 1
            state = env.snapshot()
            late = [step for step in state["stockout_steps"] if step > 10]
            rows.append((state["cash"], state["stockouts"], state["service_rate"], late))
        cash = [row[0] for row in rows]
        stockouts = [row[1] for row in rows]
        service = [row[2] for row in rows]
        late_max = max((max(row[3], default=0) for row in rows), default=0)
        print(
            f"  {name:12} cash {min(cash):6.2f}-{max(cash):6.2f} | "
            f"stk max={max(stockouts):2d} | svc min={min(service):.3f} | late={late_max}"
        )
