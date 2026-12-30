from pathlib import Path
import gymnasium as gym
import mujoco
import numpy as np

SCENE_PATH = Path(__file__).parent / "station.xml"

# The arm
ARM = ["arm_shoulder_pan", "arm_shoulder_lift", "arm_elbow_flex", "arm_wrist_flex", "arm_wrist_roll"]
GRASP_POINT = np.array([0.009, 0.0, -0.085])  # between the jaws, in the gripper's own frame
GRIPPER_CLOSED = -0.17
GRIPPER_RELEASED = 1.6
GRIP_FORCE_LIMIT = 0.5             # N·m: a gentle squeeze (the motor can do 2.94)

# What the agent chooses: each action number (-1 to 1) is stretched onto one of these ranges
TILT_RANGE = (15.0, 55.0)  # degrees away from straight down
YAW_RANGE = (-90.0, 90.0)  # degrees: which way the jaws open
DEPTH_RANGE = (0.0, 0.045)  # metres below the item's top where the jaws close
OPENING_RANGE = (0.25, 1.40)  # radians of gripper opening before the grasp

# Domain randomization: what changes from one attempt to the next
CORKS = ["cork_1", "cork_2", "cork_3"]
CORK_MASS_RANGE = (0.006, 0.011)  # Kg
CORK_SIDE_FRICTION_RANGE = (0.35, 0.60)
CORK_END_FRICTION_RANGE = (0.20, 0.38)
FLOOR_FRICTION_RANGE = (0.25, 0.40)
START_JITTER = 0.005  # metres: how far each item's drop point can shift

ITEMS = ["cork_1", "cork_2", "cork_3", "shampoo_cap", "ball_blue_1", "ball_blue_2"]

class GraspEnv(gym.Env):
    """One attempt per episode: look at the item, choose grasp settings, run the scripted pick, get scored."""
    def __init__(self, item=None, randomize=True, seed=None):
        self.fixed_item = item  # None: a random item every episode
        self.item = item or ITEMS[0]
        self.randomize = randomize
        self.model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        m = self.model
        self.arm_qpos = np.array([m.joint(n).qposadr[0] for n in ARM])
        self.arm_dofs = np.array([m.joint(n).dofadr[0] for n in ARM])
        self.arm_low = np.array([m.joint(n).range[0] for n in ARM])
        self.arm_high = np.array([m.joint(n).range[1] for n in ARM])
        self.arm_ids = [m.actuator(n).id for n in ARM]
        self.gripper_id = m.actuator("arm_gripper").id
        self.gripper_body = m.body("arm_gripper").id
        m.actuator_forcerange[self.gripper_id] = [-GRIP_FORCE_LIMIT, GRIP_FORCE_LIMIT]

        # Remember the original values so each episode randomizes from the same starting point
        self.cork_geoms = {c: [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(c).id] for c in CORKS}
        self.floor_geom = m.geom("floor").id
        self.item_joints = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                            and not m.body(m.jnt_bodyid[j]).name.startswith("basket")]
        self.original_mass = {c: m.body_mass[m.body(c).id] for c in CORKS}
        self.original_inertia = {c: m.body_inertia[m.body(c).id].copy() for c in CORKS}

        # Each item's size, read from its first shape: (radius, height) in metres
        self.item_size = {}
        for name in ITEMS:
            geom = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(name).id)
            radius = m.geom_size[geom, 0]
            is_sphere = m.geom_type[geom] == mujoco.mjtGeom.mjGEOM_SPHERE
            self.item_size[name] = (radius, 2 * radius if is_sphere else 2 * m.geom_size[geom, 1])

        # Observation: position relative to its basket's centre, up-direction, whether it is a ball, and its size
        self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(9,), dtype=np.float32)
        # Action: tilt, yaw, grasp height, gripper opening, each from -1 to 1
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)

        if self.randomize:
            for cork, geoms in self.cork_geoms.items():
                body = m.body(cork).id
                mass = self.rng.uniform(*CORK_MASS_RANGE)
                m.body_mass[body] = mass
                m.body_inertia[body] = self.original_inertia[cork] * mass / self.original_mass[cork]
                m.geom_friction[geoms[0], 0] = self.rng.uniform(*CORK_SIDE_FRICTION_RANGE)
                m.geom_friction[geoms[1], 0] = self.rng.uniform(*CORK_END_FRICTION_RANGE)
            m.geom_friction[self.floor_geom, 0] = self.rng.uniform(*FLOOR_FRICTION_RANGE)
            mujoco.mj_setConst(m, d)         # recompute what MuJoCo pre-calculated from the old masses
            for j in self.item_joints:
                adr = m.jnt_qposadr[j]
                d.qpos[adr:adr + 2] += self.rng.uniform(-START_JITTER, START_JITTER, 2)

        for _ in range(300):  # let everything drop and settle
            mujoco.mj_step(m, d)
        self.item = self.fixed_item or ITEMS[self.rng.integers(len(ITEMS))]
        return self._observe(), {"item": self.item}

    def _source_basket(self, item):
        """The basket the item starts in: whichever of baskets 1 and 2 is closest."""
        item_xy = self.data.body(item).xpos[:2]
        return min(["basket1", "basket2"], key=lambda b: np.linalg.norm(self.data.body(b).xpos[:2] - item_xy))

    def _observe(self):
        body = self.data.body(self.item)
        offset = body.xpos - self.data.body(self._source_basket(self.item)).xpos
        is_ball = 1.0 if self.item.startswith("ball") else 0.0
        # A ball's orientation is random as it rolls, so it would only add noise: report "upright"
        up = np.array([0.0, 0.0, 1.0]) if is_ball else body.xmat.reshape(3, 3)[:, 2]
        radius, height = self.item_size[self.item]
        return np.concatenate([offset / 0.1, up, [is_ball, radius / 0.03, height / 0.06]]).astype(np.float32)

    # One attempt
    def step(self, action):
        a = np.clip(action, -1.0, 1.0)
        stretch = lambda value, low_high: low_high[0] + (value + 1) / 2 * (low_high[1] - low_high[0])
        tilt, yaw = stretch(a[0], TILT_RANGE), stretch(a[1], YAW_RANGE)
        depth, opening = stretch(a[2], DEPTH_RANGE), stretch(a[3], OPENING_RANGE)
        item_top = self.data.body(self.item).xpos[2] + self.item_size[self.item][1] / 2
        height = item_top - depth

        outcome = self._attempt(tilt, yaw, height, opening)
        reward = {"SUCCESS": 1.0, "dropped before release": 0.25, "missed": 0.25}.get(outcome, 0.0)
        info = {"item": self.item, "outcome": outcome, "tilt": tilt, "yaw": yaw, "height": height, "opening": opening}
        return self._observe(), reward, True, False, info

    def _attempt(self, tilt, yaw, height, opening):
        d = self.data
        item_xyz = d.body(self.item).xpos.copy()
        basket3_xyz = d.body("basket3").xpos.copy()
        grasp = np.array([item_xyz[0], item_xyz[1], height])
        pointing, jaws = self._approach_directions(tilt, yaw)
        source = self._source_basket(self.item)
        source_start = d.body(source).xpos.copy()
        current = d.qpos[self.arm_qpos].copy()
        pre_grasp = self._solve_ik(grasp - 0.07 * pointing, pointing, jaws, current)
        at_grasp = self._solve_ik(grasp, pointing, jaws, pre_grasp)
        lifted = self._solve_ik(grasp + [0, 0, 0.12], pointing, jaws, at_grasp, 0.05)
        above_basket3 = self._solve_ik(basket3_xyz + [0, 0, 0.17], pointing, jaws, lifted, 0.05)
        release = self._solve_ik(basket3_xyz + [0, 0, 0.12], pointing, jaws, above_basket3, 0.05)

        self._move_to(pre_grasp, opening, 1.0)
        self._move_to(at_grasp, opening, 1.0)
        self._move_to(at_grasp, GRIPPER_CLOSED, 0.8)
        self._move_to(lifted, GRIPPER_CLOSED, 1.0)
        if d.body(source).xpos[2] - source_start[2] > 0.01:
            return "lifted the basket"  # the jaws caught the basket wall too
        if not self._is_held():
            return "never lifted"            # stop early: nothing left to learn from this attempt
        self._move_to(above_basket3, GRIPPER_CLOSED, 1.2)
        self._move_to(release, GRIPPER_CLOSED, 0.8)
        if not self._is_held():
            return "dropped before release"
        self._move_to(release, GRIPPER_RELEASED, 1.8)
        offset = d.body(self.item).xpos - d.body("basket3").xpos
        inside = abs(offset[0]) < 0.055 and abs(offset[1]) < 0.055 and d.body(self.item).xpos[2] < 0.12  # 0.12: items may rest on others
        return "SUCCESS" if inside else "missed"

    # The same helpers as pick_place.py
    def _grasp_frame(self, d):
        rotation = d.xmat[self.gripper_body].reshape(3, 3)
        return rotation, d.xpos[self.gripper_body] + rotation @ GRASP_POINT

    def _is_held(self):
        _, point = self._grasp_frame(self.data)
        item_xyz = self.data.body(self.item).xpos
        return np.linalg.norm(item_xyz - point) < 0.03 and item_xyz[2] > 0.07

    @staticmethod
    def _approach_directions(tilt_deg, yaw_deg):
        tilt = np.radians(tilt_deg)
        pointing = np.array([0.0, np.sin(tilt), -np.cos(tilt)])
        yaw = np.radians(yaw_deg)
        jaws = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        jaws = jaws - (jaws @ pointing) * pointing
        return pointing, jaws / np.linalg.norm(jaws)

    def _solve_ik(self, target, pointing, jaws, start_angles, rotation_weight=0.15, iterations=400):
        m = self.model
        scratch = mujoco.MjData(m)
        scratch.qpos[:] = self.data.qpos
        angles = start_angles.copy()
        jac_move = np.zeros((3, m.nv))
        jac_turn = np.zeros((3, m.nv))
        for _ in range(iterations):
            scratch.qpos[self.arm_qpos] = angles
            mujoco.mj_kinematics(m, scratch)
            mujoco.mj_comPos(m, scratch)
            rotation, point = self._grasp_frame(scratch)
            mujoco.mj_jac(m, scratch, jac_move, jac_turn, point, self.gripper_body)
            position_error = target - point
            turn_error = np.cross(-rotation[:, 2], pointing) + np.cross(rotation[:, 0], jaws)
            jac = np.vstack([jac_move[:, self.arm_dofs], rotation_weight * jac_turn[:, self.arm_dofs]])
            error = np.concatenate([position_error, rotation_weight * turn_error])
            step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), error)
            angles = np.clip(angles + 0.5 * step, self.arm_low, self.arm_high)
        return angles

    def _move_to(self, angles, gripper, seconds):
        m, d = self.model, self.data
        start = d.ctrl[self.arm_ids].copy()
        steps = int(seconds / m.opt.timestep)
        for i in range(steps):
            fraction = min(1.0, (i + 1) / (0.7 * steps))
            d.ctrl[self.arm_ids] = start + (angles - start) * fraction
            d.ctrl[self.gripper_id] = gripper
            mujoco.mj_step(m, d)

