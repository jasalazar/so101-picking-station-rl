import time
from pathlib import Path
import mujoco
import mujoco.viewer
import numpy as np

SCENE_PATH = Path(__file__).parent / "station.xml"

model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
data = mujoco.MjData(model)

# Arm motors, in the order of data.ctrl. Each one is a *position* motor:
# its control value is the angle (radians) the joint should move to.

ARM = ["arm_shoulder_pan", "arm_shoulder_lift", "arm_elbow_flex", "arm_wrist_flex", "arm_wrist_roll"]
GRIPPER = "arm_gripper"
arm_ids = [model.actuator(name).id for name in ARM]
gripper_id = model.actuator(GRIPPER).id

GRIPPER_OPEN = 1.2
GRIPPER_CLOSED = 0.0

# Joint angles (radians) for: pan, lift, elbow, wrist flex, wrist roll
POSES = [
    ("start (all zeros)", [0.0, 0.0, 0.0, 0.0, 0.0], GRIPPER_CLOSED),
    ("above basket 2", [0.0, -0.32, -0.31, 1.66, 0.07], GRIPPER_OPEN),
    ("inside basket 2", [0.0, -0.37, 0.58, 1.49, 0.07], GRIPPER_OPEN),
    ("close gripper", [0.0, -0.37, 0.58, 1.49, 0.07], GRIPPER_CLOSED),
    ("lift", [0.0, -0.32, -0.31, 1.66, 0.07], GRIPPER_CLOSED),
    ("turn to basket 3", [0.81, -0.32, -0.31, 1.66, 0.07], GRIPPER_CLOSED),
    ("turn to basket 1", [-0.8, -0.32, -0.31, 1.66, 0.07], GRIPPER_CLOSED),
]
SECONDS_PER_MOVE = 2.0

def gripper_position():
    return data.site("arm_gripperframe").xpos

with mujoco.viewer.launch_passive(model, data) as viewer:
    # Let the items drop into their baskets first
    for _ in range(int(1.5 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    viewer.sync()

    for name, joints, gripper in POSES:
        start = data.ctrl[arm_ids].copy()
        target = np.array(joints)
        steps = int(SECONDS_PER_MOVE / model.opt.timestep)
        for i in range(steps):
            if not viewer.is_running():
                break
            # Move the targets smoothly over the first 70% of the time, then hold
            fraction = min(1.0, (i+1) / (0.7 * steps))
            data.ctrl[arm_ids] = start + (target - start) * fraction
            data.ctrl[gripper_id] = gripper
            mujoco.mj_step(model, data)
            if i % 4 == 0:
                viewer.sync()
                time.sleep(4 * model.opt.timestep)  # Roughly realtime
        x, y, z = gripper_position()
        print(f"{name:18s} gripper tip at x={x:.3f}  y={y:.3f}  z={z:.3f} (m)")

    print("Done. Close the window to exit.")
    while viewer.is_running():
        time.sleep(0.1)
