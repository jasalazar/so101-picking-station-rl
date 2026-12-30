from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO

from order_env_menu import MenuOrderEnv

HERE = Path(__file__).parent
MODEL_NAME = "order_menu_ppo"
ORDERS = 3
FIRST_SEED = 9000          # the same unseen orders as evaluate_orders.py and watch_order.py
SIZE = 1080                # square video, in pixels
FPS = 40                   # frames per second of video
STEPS_PER_FRAME = 5        # 5 simulation steps of 0.005 s = one frame every 0.025 s: real-time speed
ATTEMPT_HOLD = 0.6         # seconds to show each attempt's result
ORDER_HOLD = 1.5           # seconds to show each order's result
OUTPUT = HERE / "videos" / "full_orders.mp4"
TITLE = "SO-101 picking station: full orders"
GREEN, ORANGE, WHITE = (120, 200, 120), (232, 100, 44), (246, 244, 239)


class RecordedOrderEnv(MenuOrderEnv):
    """The same order task, but every few simulation steps it adds a frame to the video."""

    video = None
    caption = ""

    def _move_to(self, angles, gripper, seconds):
        m, d = self.model, self.data
        start = d.ctrl[self.arm_ids].copy()
        steps = int(seconds / m.opt.timestep)
        for i in range(steps):
            fraction = min(1.0, (i + 1) / (0.7 * steps))
            d.ctrl[self.arm_ids] = start + (angles - start) * fraction
            d.ctrl[self.gripper_id] = gripper
            mujoco.mj_step(m, d)
            if self.video is not None and i % STEPS_PER_FRAME == 0:
                self.video.append_data(frame(self.caption))


model = PPO.load(HERE / MODEL_NAME)
env = RecordedOrderEnv()

# The renderer's picture size must fit inside MuJoCo's off-screen buffer
env.model.vis.global_.offwidth = SIZE
env.model.vis.global_.offheight = SIZE
renderer = mujoco.Renderer(env.model, SIZE, SIZE)

camera = mujoco.MjvCamera()
camera.lookat[:] = [0.50, -0.25, 0.06]   # the middle of the three baskets
camera.distance = 0.85
camera.elevation = -42                   # degrees: looking down at an angle
camera.azimuth = 140                     # from the open side of the room, away from the walls

font = ImageFont.load_default(size=44)
small_font = ImageFont.load_default(size=36)


def frame(caption, result="", colour=WHITE):
    renderer.update_scene(env.data, camera=camera)
    picture = Image.fromarray(renderer.render())
    draw = ImageDraw.Draw(picture)
    draw.text((40, 36), TITLE, font=font, fill=WHITE)
    draw.text((40, 96), caption, font=small_font, fill=WHITE)
    if result:
        draw.text((40, 146), result, font=font, fill=colour)
    return np.asarray(picture)


def hold(video, seconds, caption, result="", colour=WHITE):
    still = frame(caption, result, colour)
    for _ in range(int(seconds * FPS)):
        video.append_data(still)


OUTPUT.parent.mkdir(exist_ok=True)
with imageio.get_writer(OUTPUT, fps=FPS, quality=8, macro_block_size=8) as video:
    for k in range(ORDERS):
        observation, _ = env.reset(seed=FIRST_SEED + k)
        print(f"Order {k + 1}: {', '.join(env.order)}")
        hold(video, 0.8, f"Order {k + 1} of {ORDERS}: {', '.join(i.replace('_', ' ') for i in env.order)}")
        while True:
            env.caption = (f"Order {k + 1} of {ORDERS}, item {env.position + 1} of 3: "
                           f"{env.item.replace('_', ' ')}, try {env.tries + 1}")
            env.video = video
            action, _ = model.predict(observation, deterministic=True)
            observation, _, done, _, info = env.step(action)
            env.video = None
            print(f"  {info['item']:12s} {info['outcome']}{'  -> in basket 3' if info['placed'] else ''}")
            hold(video, ATTEMPT_HOLD, env.caption, info["outcome"], GREEN if info["placed"] else ORANGE)
            if done:
                break
        if info["order_complete"]:
            hold(video, ORDER_HOLD, f"Order {k + 1} of {ORDERS}", "ORDER COMPLETE", GREEN)
        else:
            hold(video, ORDER_HOLD, f"Order {k + 1} of {ORDERS}", "Order failed", ORANGE)

print(f"Saved {OUTPUT}")
