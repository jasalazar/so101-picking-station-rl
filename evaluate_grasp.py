from collections import Counter
import numpy as np
from stable_baselines3 import PPO
from grasp_env import GraspEnv, DEPTH_RANGE, OPENING_RANGE, TILT_RANGE, YAW_RANGE

ATTEMPTS = 100
FIRST_SEED = 5000  # different from training, so these are situations it has never seen
ITEM = "shampoo_cap"       # cork_1, cork_2, cork_3, shampoo_cap

def to_action(value, value_range):
    """The reverse of the environment's stretch: a real setting back to a number from -1 to 1."""
    return 2 * (value - value_range[0]) / (value_range[1] - value_range[0]) - 1


hand_tuned = np.array([to_action(35, TILT_RANGE), to_action(45, YAW_RANGE),
                       to_action(0.019, DEPTH_RANGE), to_action(0.45, OPENING_RANGE)], dtype=np.float32)
model = PPO.load("grasp_ppo")
env = GraspEnv(item=ITEM)

for who in ["hand-tuned", "learned"]:
    outcomes = Counter()
    for k in range(ATTEMPTS):
        observation, _ = env.reset(seed=FIRST_SEED + k)
        if who == "learned":
            action, _ = model.predict(observation, deterministic=True)
        else:
            action = hand_tuned
        _, _, _, _, info = env.step(action)
        outcomes[info["outcome"]] += 1
    print(f"{who:10s}: {outcomes['SUCCESS']}/{ATTEMPTS} successes  {dict(outcomes)}")
    print(f"last settings: tilt {info['tilt']:.0f}°, yaw {info['yaw']:.0f}°,"
          f" height {info['height']:.3f} m, opening {info['opening']:.2f}")
