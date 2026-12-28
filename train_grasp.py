
import time
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from grasp_env import GraspEnv

TOTAL_ATTEMPTS = 16384      # each episode is one grasp attempt
PARALLEL_ENVS = 2          # simulations running side by side
MODEL_NAME = "grasp_ppo"

class ProgressReport(BaseCallback):
    """After every batch of attempts, print how the most recent 512 attempts went."""

    def __init__(self):
        super().__init__()
        self.outcomes = []
        self.items = []
        self.start = time.time()

    def _on_step(self):
        for info in self.locals["infos"]:
            self.outcomes.append(info["outcome"])
            self.items.append(info["item"])
        return True

    def _on_rollout_end(self):
        recent = self.outcomes[-512:]
        success = 100 * recent.count("SUCCESS") / len(recent)
        lifted = 100 * (1 - recent.count("never lifted") / len(recent))
        balls = [o for o, i in zip(recent, self.items[-512:]) if i.startswith("ball")]
        ball_success = 100 * balls.count("SUCCESS") / max(1, len(balls))
        print(f"{self.num_timesteps:5d} attempts | success {success:3.0f}% | balls {ball_success:3.0f}%"
              f" | lifted {lifted:3.0f}% | {time.time() - self.start:4.0f} s")

if __name__ == "__main__":
    env = make_vec_env(GraspEnv, n_envs=PARALLEL_ENVS, vec_env_cls=SubprocVecEnv, seed=0)
    model = PPO("MlpPolicy", env, n_steps=256, batch_size=128, gamma=0.0, seed=0)
    model.learn(TOTAL_ATTEMPTS, callback=ProgressReport())
    model.save(MODEL_NAME)
    print(f"Saved {MODEL_NAME}.zip")
