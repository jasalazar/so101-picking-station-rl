import mujoco
import numpy as np

from grasp_env import GraspEnv

CAPS = ["cork_1", "cork_2", "cork_3", "shampoo_cap"]
MAX_TRIES = 3              # attempts per item before the order is given up


class OrderEnv(GraspEnv):
    """One episode is a whole order: a random cap from basket 2, then both balls from basket 1, into basket 3.

    Each step is still one grasp attempt on the current item, so the learner practises the situations
    real orders create: a ball left alone in basket 1, and items landing on others in basket 3.
    """

    def __init__(self, seed=None, partway_chance=0.0):
        super().__init__(item=None, seed=seed)
        self.partway_chance = partway_chance  # training only: how often an order starts partway through

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)  # randomize and settle the station
        self.order = [CAPS[self.rng.integers(len(CAPS))], "ball_blue_1", "ball_blue_2"]
        self.position = 0         # which item of the order we are on
        if self.rng.random() < self.partway_chance:
            self.position = int(self.rng.integers(1, len(self.order)))   # skip ahead to item 2 or 3
            for done_item in self.order[:self.position]:
                self._place_in_basket3(done_item)
            if "ball_blue_1" in self.order[:self.position]:
                self._scatter("ball_blue_2")  # picking ball 1 knocks ball 2 around in real orders
            for _ in range(300):  # let everything settle, including a ball left alone in basket 1
                mujoco.mj_step(self.model, self.data)
        self.tries = 0
        self.item = self.order[self.position]
        return self._observe(), {"item": self.item}

    def _scatter(self, item):
        """Move a ball to a random spot in its basket, like the knocks it gets during real orders."""
        m, d = self.model, self.data
        joint = m.body(item).jntadr[0]
        adr, dof = m.jnt_qposadr[joint], m.jnt_dofadr[joint]
        spot = d.body("basket1").xpos[:2] + self.rng.uniform(-0.022, 0.022, 2)
        d.qpos[adr:adr + 3] = [spot[0], spot[1], 0.035]
        d.qvel[dof:dof + 6] = 0
        mujoco.mj_forward(m, d)

    def _place_in_basket3(self, item):
        """Training shortcut: put an item in basket 3 as if it had already been picked."""
        m, d = self.model, self.data
        joint = m.body(item).jntadr[0]
        adr, dof = m.jnt_qposadr[joint], m.jnt_dofadr[joint]
        target = d.body("basket3").xpos[:2] + self.rng.uniform(-0.02, 0.02, 2)
        d.qpos[adr:adr + 3] = [target[0], target[1], 0.10]
        d.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
        d.qvel[dof:dof + 6] = 0
        mujoco.mj_forward(m, d)

    def _in_basket(self, item, basket):
        offset = self.data.body(item).xpos - self.data.body(basket).xpos
        return abs(offset[0]) < 0.055 and abs(offset[1]) < 0.055 and self.data.body(item).xpos[2] < 0.12

    def step(self, action):
        source = self._source_basket(self.item)
        _, reward, _, _, info = super().step(action)  # one grasp attempt on the current item
        for _ in range(200):                           # let everything settle before checking
            mujoco.mj_step(self.model, self.data)
        placed = self._in_basket(self.item, "basket3")
        if not placed:
            reward = min(reward, 0.25)                 # a "success" that bounced out does not count
        self.tries += 1

        failed = False
        if placed:
            self.position += 1
            self.tries = 0
        elif self.tries >= MAX_TRIES or not self._in_basket(self.item, source):
            failed = True                              # out of tries, or the item is out of reach

        complete = self.position == len(self.order)
        info.update(placed=placed, order_complete=complete, order_failed=failed)
        if not (complete or failed):
            self.item = self.order[self.position]
        return self._observe(), reward, complete or failed, False, info
