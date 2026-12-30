import time

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from order_env_menu import MenuOrderEnv

TOTAL_ATTEMPTS = 49152     # each step is one grasp attempt inside an order (about an hour on a MacBook Pro)
PARALLEL_ENVS = 2          # simulations running side by side
PARTWAY_CHANCE = 0.5      # half the training orders start at item 2 or 3
MODEL_NAME = "order_menu_ppo"


class ProgressReport(BaseCallback):
    """After every batch, print how recent attempts and recent orders went."""

    def __init__(self):
        super().__init__()
        self.outcomes = []
        self.items = []
        self.orders = []       # True for a completed order, False for a failed one
        self.start = time.time()

    def _on_step(self):
        for info in self.locals["infos"]:
            self.outcomes.append(info["outcome"])
            self.items.append(info["item"])
            if info["order_complete"] or info["order_failed"]:
                self.orders.append(info["order_complete"])
        return True

    def _on_rollout_end(self):
        recent = self.outcomes[-512:]
        success = 100 * recent.count("SUCCESS") / len(recent)
        balls = [o for o, i in zip(recent, self.items[-512:]) if i.startswith("ball")]
        ball_success = 100 * balls.count("SUCCESS") / max(1, len(balls))
        orders = self.orders[-100:]
        completed = 100 * sum(orders) / max(1, len(orders))
        print(f"{self.num_timesteps:5d} attempts | success {success:3.0f}% | balls {ball_success:3.0f}%"
              f" | orders completed {completed:3.0f}% | {time.time() - self.start:4.0f} s")


if __name__ == "__main__":
    env = make_vec_env(MenuOrderEnv, n_envs=PARALLEL_ENVS, vec_env_cls=SubprocVecEnv, seed=0,
                       env_kwargs={"partway_chance": PARTWAY_CHANCE})
    model = PPO("MlpPolicy", env, n_steps=256, batch_size=128, gamma=0.0, seed=0)
    model.learn(TOTAL_ATTEMPTS, callback=ProgressReport())
    model.save(MODEL_NAME)
    print(f"Saved {MODEL_NAME}.zip")
