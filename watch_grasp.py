import time
import mujoco
import mujoco.viewer
from stable_baselines3 import PPO
from grasp_env import GraspEnv

MODEL_NAME = "grasp_ppo"
ATTEMPTS = 5
FIRST_SEED = 5000  # the same unseen situations as evaluate_grasp.py

class WatchedGraspEnv(GraspEnv):
    """The same environment, but every arm movement is shown in the viewer at real speed."""
    viewer = None

    def _move_to(self, angles, gripper, seconds):
        m, d = self.model, self.data
        start = d.ctrl[self.arm_ids].copy()
        steps = int(seconds / m.opt.timestep)
        for i in range(steps):
            fraction = min(1.0, (i + 1) / (0.7 * steps))
            d.ctrl[self.arm_ids] = start + (angles - start) * fraction
            d.ctrl[self.gripper_id] = gripper
            mujoco.mj_step(m, d)
            if i % 4 == 0 and self.viewer is not None and self.viewer.is_running():
                self.viewer.sync()
                time.sleep(4 * m.opt.timestep)

model = PPO.load(MODEL_NAME)
env = WatchedGraspEnv()

with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
    env.viewer = viewer
    for k in range(ATTEMPTS):
        observation, _ = env.reset(seed=FIRST_SEED + k)
        viewer.sync()
        time.sleep(1.0)  # a moment to see the new starting positions
        action, _ = model.predict(observation, deterministic=True)
        _, _, _, _, info = env.step(action)
        print(f"attempt {k + 1}: {info['item']:12s} {info['outcome']}")
        time.sleep(1.5)                      # a moment to see the result
        if not viewer.is_running():
            break

    while viewer.is_running():
        time.sleep(0.1)
