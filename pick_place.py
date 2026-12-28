import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

SCENE_PATH = Path(__file__).parent / "station.xml"

# --- What to pick, and how ---------------------------------------------------------------
ITEM = "cork_3"            # cork_1, cork_2, cork_3, shampoo_cap, ball_red_1, ball_red_2, ball_blue_1, ball_blue_2
TILT_DEG = 15              # how far the gripper leans away from straight down
YAW_DEG = 0               # which way the jaws open, measured around the vertical
GRASP_HEIGHT = 0.031       # metres above the floor where the jaws close on the item
GRIPPER_OPEN = 0.25         # radians: about 8.7 cm between the jaws, for a 6 cm ball
GRIPPER_CLOSED = -0.17     # radians: squeeze as far as the joint allows
GRIPPER_RELEASE = 1.6      # radians: open wide to let go
GRIP_FORCE_LIMIT = 0.5     # N·m: a gentle squeeze (the motor can do 2.94)

# --- The arm --------------------------------------------------------------------------------
ARM = ["arm_shoulder_pan", "arm_shoulder_lift", "arm_elbow_flex", "arm_wrist_flex", "arm_wrist_roll"]
GRASP_POINT = np.array([0.009, 0.0, -0.085])   # between the jaws, in the gripper's own frame

model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
data = mujoco.MjData(model)

arm_qpos = np.array([model.joint(name).qposadr[0] for name in ARM])   # where each angle lives in data.qpos
arm_dofs = np.array([model.joint(name).dofadr[0] for name in ARM])    # its column in the Jacobian
arm_low = np.array([model.joint(name).range[0] for name in ARM])
arm_high = np.array([model.joint(name).range[1] for name in ARM])
arm_ids = [model.actuator(name).id for name in ARM]
gripper_id = model.actuator("arm_gripper").id
gripper_body = model.body("arm_gripper").id
model.actuator_forcerange[gripper_id] = [-GRIP_FORCE_LIMIT, GRIP_FORCE_LIMIT]


def grasp_frame(d):
    """Rotation of the gripper and world position of its grasp point."""
    rotation = d.xmat[gripper_body].reshape(3, 3)
    return rotation, d.xpos[gripper_body] + rotation @ GRASP_POINT


def is_held(item):
    """True if the item hangs between the jaws: close to the grasp point and well above the floor."""
    _, point = grasp_frame(data)
    item_xyz = data.body(item).xpos
    return np.linalg.norm(item_xyz - point) < 0.03 and item_xyz[2] > 0.07

def approach_directions(tilt_deg, yaw_deg):
    """Where the gripper should point (mostly down) and which way its jaws should open (sideways)."""
    tilt = np.radians(tilt_deg)
    pointing = np.array([0.0, np.sin(tilt), -np.cos(tilt)])          # down, leaning away from the robot
    yaw = np.radians(yaw_deg)
    jaws = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    jaws = jaws - (jaws @ pointing) * pointing                         # make it perpendicular to pointing
    return pointing, jaws / np.linalg.norm(jaws)


def solve_ik(target, pointing, jaws, start_angles, rotation_weight=0.15, iterations=400):
    """Inverse kinematics: find joint angles that put the grasp point on target, facing the given way.

    Works on a scratch copy of the simulation, nudging the angles a little at a time
    in the direction that reduces the error (damped least squares).
    """
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    angles = start_angles.copy()
    for _ in range(iterations):
        scratch.qpos[arm_qpos] = angles
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)
        rotation, point = grasp_frame(scratch)

        # Jacobian: how the grasp point moves and turns when each joint turns a little
        jac_move = np.zeros((3, model.nv))
        jac_turn = np.zeros((3, model.nv))
        mujoco.mj_jac(model, scratch, jac_move, jac_turn, point, gripper_body)

        position_error = target - point
        turn_error = np.cross(-rotation[:, 2], pointing)
        if jaws is not None:
            turn_error = turn_error + np.cross(rotation[:, 0], jaws)

        jac = np.vstack([jac_move[:, arm_dofs], rotation_weight * jac_turn[:, arm_dofs]])
        error = np.concatenate([position_error, rotation_weight * turn_error])
        step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), error)
        angles = np.clip(angles + 0.5 * step, arm_low, arm_high)
    return angles


def move_to(viewer, angles, gripper, seconds):
    """Glide the arm's targets to new angles, then hold, while the simulation runs."""
    start = data.ctrl[arm_ids].copy()
    steps = int(seconds / model.opt.timestep)
    for i in range(steps):
        fraction = min(1.0, (i + 1) / (0.7 * steps))
        data.ctrl[arm_ids] = start + (angles - start) * fraction
        data.ctrl[gripper_id] = gripper
        mujoco.mj_step(model, data)
        if i % 4 == 0 and viewer.is_running():
            viewer.sync()
            time.sleep(4 * model.opt.timestep)


with mujoco.viewer.launch_passive(model, data) as viewer:
    # 1. Let the items settle into their baskets
    for _ in range(300):
        mujoco.mj_step(model, data)
    viewer.sync()

    # 2. Plan the waypoints, using where the item and basket 3 actually are
    item_xyz = data.body(ITEM).xpos.copy()
    basket3_xyz = data.body("basket3").xpos.copy()
    baskets_start = {name: data.body(name).xpos.copy() for name in ["basket1", "basket2", "basket3"]}
    grasp = np.array([item_xyz[0], item_xyz[1], GRASP_HEIGHT])
    pointing, jaws = approach_directions(TILT_DEG, YAW_DEG)

    current = data.qpos[arm_qpos].copy()
    pre_grasp = solve_ik(grasp - 0.07 * pointing, pointing, jaws, current)
    at_grasp = solve_ik(grasp, pointing, jaws, pre_grasp)
    lifted = solve_ik(grasp + [0, 0, 0.12], pointing, jaws, at_grasp, rotation_weight=0.05)
    above_basket3 = solve_ik(basket3_xyz + [0, 0, 0.17], pointing, jaws, lifted, rotation_weight=0.05)
    release = solve_ik(basket3_xyz + [0, 0, 0.12], pointing, jaws, above_basket3, rotation_weight=0.05)

    # 3. Execute: name, joint angles, gripper, seconds
    plan = [
        ("approach", pre_grasp, GRIPPER_OPEN, 1.0),
        ("reach", at_grasp, GRIPPER_OPEN, 1.0),
        ("grasp", at_grasp, GRIPPER_CLOSED, 0.8),
        ("lift", lifted, GRIPPER_CLOSED, 1.0),
        ("carry", above_basket3, GRIPPER_CLOSED, 1.2),
        ("lower", release, GRIPPER_CLOSED, 0.8),
        ("release", release, GRIPPER_RELEASE, 1.8),
        ("retreat", above_basket3, GRIPPER_RELEASE, 0.8),
    ]
    for name, angles, gripper, seconds in plan:
        move_to(viewer, angles, gripper, seconds)
        print(f"{name:9s} {ITEM} at {np.round(data.body(ITEM).xpos, 3)}")
        if name == "lift":
            lifted = is_held(ITEM)
        if name == "lower":
            held_before_release = is_held(ITEM)

    # 4. Success check: is the item inside basket 3?
    offset = data.body(ITEM).xpos - data.body("basket3").xpos
    inside = abs(offset[0]) < 0.055 and abs(offset[1]) < 0.055 and data.body(ITEM).xpos[2] < 0.08
    basket_moved_cm = 100 * np.linalg.norm(data.body("basket3").xpos - basket3_xyz)
    if inside and held_before_release:
        outcome = "SUCCESS: carried and released into basket 3"
    elif inside:
        outcome = "LUCKY: slipped out before release, but landed in basket 3"
    elif held_before_release:
        outcome = "FAIL: held until release, but missed basket 3"
    elif not lifted:
        outcome = "FAIL: never lifted"
    else:
        outcome = "FAIL: dropped before release"    
    print(f"\n{outcome} (basket 3 moved {basket_moved_cm:.1f} cm)")    

    for name, start_xyz in baskets_start.items():
        print(f"{name} moved {100 * np.linalg.norm(data.body(name).xpos - start_xyz):.1f} cm")

    while viewer.is_running():
        time.sleep(0.1)
