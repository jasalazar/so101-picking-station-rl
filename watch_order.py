import time

import mujoco
import mujoco.viewer
from stable_baselines3 import PPO

from order_env_menu import MenuOrderEnv

MODEL_NAME = "order_menu_ppo"
ORDERS = 3
FIRST_SEED = 9000          # the same unseen orders as evaluate_orders.py


class WatchedOrderEnv(MenuOrderEnv):
    """The same order task, but every arm movement is shown in the viewer at real speed."""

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
env = WatchedOrderEnv()

with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
    env.viewer = viewer
    for k in range(ORDERS):
        observation, _ = env.reset(seed=FIRST_SEED + k)
        print(f"Order {k + 1}: {', '.join(env.order)}")
        viewer.sync()
        time.sleep(1.0)                          # a moment to see the starting layout
        while viewer.is_running():
            action, _ = model.predict(observation, deterministic=True)
            observation, _, done, _, info = env.step(action)
            viewer.sync()
            placed = "  -> in basket 3" if info["placed"] else ""
            print(f"  {info['item']:12s} {info['outcome']}{placed}")
            if done:
                break
        print("  ORDER COMPLETE" if info["order_complete"] else "  order failed")
        time.sleep(1.5)                          # a moment to see the result
        if not viewer.is_running():
            break

    while viewer.is_running():
        time.sleep(0.1)
