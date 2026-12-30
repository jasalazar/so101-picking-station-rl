import gymnasium as gym
import numpy as np

import grasp_env as G
from order_env import OrderEnv

# The menu: the learner picks one entry from each list
TILTS = [15.0, 25.0, 35.0]
YAWS = [-90.0, -67.5, -45.0, -22.5, 0.0, 22.5, 45.0, 67.5, 90.0]
DEPTHS = [0.0, 0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.045]
OPENINGS = [0.25, 0.40, 0.55, 0.70, 0.85, 1.00, 1.20, 1.40]


def to_action(value, value_range):
    return 2 * (value - value_range[0]) / (value_range[1] - value_range[0]) - 1


class MenuOrderEnv(OrderEnv):
    """The same order task, but each setting is chosen from a short menu instead of a continuous dial."""

    def __init__(self, seed=None, partway_chance=0.0):
        super().__init__(seed=seed, partway_chance=partway_chance)
        self.action_space = gym.spaces.MultiDiscrete([len(TILTS), len(YAWS), len(DEPTHS), len(OPENINGS)])

    def step(self, choice):
        tilt, yaw, depth, opening = TILTS[choice[0]], YAWS[choice[1]], DEPTHS[choice[2]], OPENINGS[choice[3]]
        action = np.array([to_action(tilt, G.TILT_RANGE), to_action(yaw, G.YAW_RANGE),
                           to_action(depth, G.DEPTH_RANGE), to_action(opening, G.OPENING_RANGE)], dtype=np.float32)
        return super().step(action)
