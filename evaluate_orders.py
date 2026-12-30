from collections import Counter

import numpy as np
from stable_baselines3 import PPO

from order_env_menu import MenuOrderEnv

MODEL_NAME = "order_menu_ppo"
ORDERS = 50
FIRST_SEED = 9000          # orders it has never seen

model = PPO.load(MODEL_NAME)
env = MenuOrderEnv()
completed = 0
attempts = []
stopped_at = Counter()
item_results = Counter()

for k in range(ORDERS):
    observation, _ = env.reset(seed=FIRST_SEED + k)
    n = 0
    while True:
        action, _ = model.predict(observation, deterministic=True)
        observation, _, done, _, info = env.step(action)
        n += 1
        kind = "ball" if info["item"].startswith("ball") else "cap"
        item_results[(kind, info["placed"])] += 1
        if done:
            break
    attempts.append(n)
    if info["order_complete"]:
        completed += 1
    else:
        stopped_at[f"{info['item']}: {info['outcome']}"] += 1

for kind in ["cap", "ball"]:
    placed, total = item_results[(kind, True)], item_results[(kind, True)] + item_results[(kind, False)]
    print(f"{kind} attempts placed in basket 3: {placed}/{total}")
print(f"Orders completed: {completed}/{ORDERS}, average attempts per order {np.mean(attempts):.1f}")
print(f"Where failed orders stopped: {dict(stopped_at)}")
