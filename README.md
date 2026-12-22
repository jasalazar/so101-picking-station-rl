# SO-101 Picking Station: Digital Twin + Learned Grasping

A MuJoCo digital twin of a real picking station in my office: an SO-101 robot arm picks bottle caps from one basket and places them in another. A scripted pick-and-place succeeded only 33–53% of the time under realistic variation; letting reinforcement learning choose the grasp settings raised that to **77–86%**.

![The simulated station](station_render.png)

## The station

Everything was measured by hand from the real setup:

- **3 baskets** (9.8 cm square base, 11.8 cm square top, 8 cm tall), positioned from tape-measure readings
- **Items:** 3 cork caps (7, 9 and 10 g), a shampoo cap, and 4 balls (5 g each)
- **Friction** from tilt tests: raise a surface until the item slides, then friction ≈ tan(angle). For example, cork on its side slid at 25°, giving 0.47
- **Robot:** the SO-101 arm from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), placed at its real position

## Results

The task: pick cork cap 3 from basket 2 and release it into basket 3. Each attempt randomizes cap masses (6–11 g), frictions and starting positions (±5 mm). Both versions were tested on the same 100 unseen attempts:

| Grasp settings | My Mac | Linux machine |
|---|---|---|
| Hand-tuned (tilt 35°, jaws 45°, height 2.8 cm, opening 0.45) | 53/100 | 33/100 |
| **Learned** (tilt 15°, jaws 0°, height 3.1 cm, opening 0.25) | **77/100** | **86/100** |

The learned settings were trained only on cork 3, but they also succeed on corks 1 and 2. Cork 1 sits closest to the robot and was **never lifted** with any hand-tuned setting.

## What I learned

- **One success proves little.** The same code, scene and robot model succeeded on one machine and failed on another, because tiny rounding differences grow during contact-heavy moments like a grasp. From then on I measured success rates over many randomized attempts.
- **An honest success check matters.** My first check counted a cap that slipped out of the gripper and happened to land in the target basket as a success. The final check labels every attempt: `SUCCESS`, `LUCKY` (slipped out early but landed inside), `never lifted`, `dropped before release`, or `missed`. A learner optimizes whatever you reward, so the reward must not count fumbles as wins.
- **Hand-tuning is brittle.** Each fix I found by hand worked in a narrow window: gripper opening 0.45 worked, but 0.4 and 0.5 did not; changing the grasp height by 4 mm broke the grasp. Under realistic variation, the hand-tuned recipe fell from 77% to 33–53%.
- **Learning plus randomization is sturdier.** The learned recipe varied by about 9 points between machines (within the noise of 100 trials); the hand-tuned one varied by 20.
- **Changing masses at run time needs `mj_setConst`.** Without it, MuJoCo keeps constants calculated from the old masses and the simulation blew up in 6 of 10 attempts.

## How it works

1. **Inverse kinematics** (damped least squares) finds the joint angles that place the point between the gripper's jaws at a target, with a chosen tilt and jaw direction.
2. **A scripted sequence** runs the pick: approach, reach, close, lift, carry over basket 3, lower, release.
3. **A Gymnasium environment** (`grasp_env.py`) turns that into a one-decision task. The agent sees the cap's position and orientation, chooses four settings (tilt, jaw direction, grasp height, gripper opening), the script runs once, and the honest check scores it.
4. **PPO** (Stable-Baselines3) learns the settings over 8,192 attempts, which took about 10 minutes on a MacBook Pro. Each episode is a single decision, so `gamma=0`.

## Running it

```bash
pip install mujoco gymnasium stable-baselines3
mjpython pick_place.py        # watch one pick in the viewer (macOS needs mjpython)
python train_grasp.py         # train the grasp settings (~10 min)
python evaluate_grasp.py      # compare hand-tuned vs learned on 100 unseen attempts
```

## Files

| File | Purpose |
|---|---|
| `station.xml` | The scene: floor, walls, baskets, items, robot mount |
| `robot/` | SO-101 model from MuJoCo Menagerie (Apache 2.0) |
| `pick_place.py` | One scripted pick-and-place in the viewer, with outcome labels |
| `grasp_env.py` | Gymnasium environment with domain randomization |
| `train_grasp.py` | PPO training with progress reports |
| `evaluate_grasp.py` | Hand-tuned vs learned comparison |
| `arm_poses.py` | Early test drive of the arm's joints |

## Limitations and next steps

- The learner chose the **same settings for every attempt**, so it found one robust recipe rather than adapting to each situation. Three of the four settings sat at the edge of their allowed range, so better values may lie beyond them.
- The main remaining failure is the cap **sliding out of the jaw tips** during the carry (18% of attempts on my Mac).
- The reward does not penalize **bumping baskets**, which the arm sometimes does.
- Only cork caps so far: the balls and the shampoo cap are next, then a full order (two items from basket 1, one from basket 2).
- Later: a camera (iPhone with ArUco markers) to locate items instead of reading their positions from the simulator.

## Related

My first project, [MuJoCo block pushing with RL](https://github.com/jasalazar/mujoco-block-push-rl), covers reward design, domain randomization and memory for a simpler pushing task.
