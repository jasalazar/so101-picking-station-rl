from collections import Counter
import numpy as np
from stable_baselines3 import PPO
from grasp_env import ITEMS, GraspEnv, DEPTH_RANGE, OPENING_RANGE, TILT_RANGE, YAW_RANGE

ATTEMPTS_PER_ITEM = 50
FIRST_SEED = 5000  # different from training, so these are situations it has never seen

def to_action(value, value_range):
    """The reverse of the environment's stretch: a real setting back to a number from -1 to 1."""
    return 2 * (value - value_range[0]) / (value_range[1] - value_range[0]) - 1

# The best single recipe from the cork-only learner, used for every item
cork_recipe = np.array([to_action(15, TILT_RANGE), to_action(0, YAW_RANGE),
                        to_action(0.016, DEPTH_RANGE), to_action(0.25, OPENING_RANGE)], dtype=np.float32)
model = PPO.load("grasp_ppo")
totals = Counter()

for item in ITEMS:
    env = GraspEnv(item=item)
    for who in ["cork recipe", "learned"]:
        outcomes = Counter()
        yaws = []
        for k in range(ATTEMPTS_PER_ITEM):
            observation, _ = env.reset(seed=FIRST_SEED + k)
            if who == "learned":
                action, _ = model.predict(observation, deterministic=True)
            else:
                action = cork_recipe
            _, _, _, _, info = env.step(action)
            outcomes[info['outcome']] += 1
            yaws.append(info["yaw"])
        totals[who] += outcomes["SUCCESS"]
        print(f"{item:12s} {who:11s}: {outcomes['SUCCESS']:2d}/{ATTEMPTS_PER_ITEM}"
              f"  jaws {np.mean(yaws):4.0f}°  {dict(outcomes)}")

attempts = ATTEMPTS_PER_ITEM * len(ITEMS)
for who, successes in totals.items():
    print(f"Total {who}: {successes}/{attempts}")
