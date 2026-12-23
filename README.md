# SO-101 Picking Station: Digital Twin + Learned Grasping

A MuJoCo digital twin of a real picking station in my office: an SO-101 robot arm picks bottle caps from one basket and places them in another. A scripted pick-and-place succeeded only 33–53% of the time under realistic variation. Reinforcement learning raised that to 77–86%, and limiting the gripper's squeeze, a fix I found by watching failures in the viewer, brought it to **94–97%**.

![The simulated station](station_render.png)

## The station

Everything was measured by hand from the real setup:

- **3 baskets** (9.8 cm square base, 11.8 cm square top, 8 cm tall), positioned from tape-measure readings
- **Items:** 3 cork caps (7, 9 and 10 g), a shampoo cap, and 4 balls (5 g each)
- **Friction** from tilt tests: raise a surface until the item slides, then friction ≈ tan(angle). For example, cork on its side slid at 25°, giving 0.47
- **Robot:** the SO-101 arm from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), placed at its real position

## Results

The task: pick cork cap 3 from basket 2 and release it into basket 3. Each attempt randomizes cap masses (6–11 g), frictions and starting positions (±5 mm). Every version was tested on the same 100 unseen attempts:

| Grasp settings | Grip | My Mac | Linux machine |
|---|---|---|---|
| Hand-tuned (tilt 35°, jaws 45°, height 2.8 cm, opening 0.45) | full strength | 53/100 | 33/100 |
| Learned (tilt 15°, jaws 0°, height 3.1 cm, opening 0.25) | full strength | 77/100 | 86/100 |
| Hand-tuned | **gentle** | **94/100** | **91/100** |
| Learned | **gentle** | **97/100** | **97/100** |

"Gentle" caps the gripper motor at 0.5 N·m instead of its full 2.94 N·m. Anywhere from 0.3 to 1.5 beat full strength.

The same learned settings, never trained on it, also pick the **shampoo cap**: 99/100 on my Mac and 100/100 on the Linux machine (hand-tuned: 93 and 95).

The learned settings were trained only on cork 3, but they also succeed on corks 1 and 2. Cork 1 sits closest to the robot and was **never lifted** with any hand-tuned setting.

## What I learned

- **Watching found what counting couldn't.** In the viewer, I saw a cap squeezed so hard it shot out of the jaws. The gripper is a position servo, so once the jaws touch the cap it pushes at full force. Capping the force lifted the hand-tuned settings from 33–53% to 91–94%. The learner could never have found this in 8,192 attempts, because grip force wasn't one of the settings it was allowed to change: what you let a learner control matters as much as how long you train it.
- **One success proves little.** The same code, scene and robot model succeeded on one machine and failed on another, because tiny rounding differences grow during contact-heavy moments like a grasp. From then on I measured success rates over many randomized attempts.
- **An honest success check matters.** My first check counted a cap that slipped out of the gripper and happened to land in the target basket as a success. The final check labels every attempt: `SUCCESS`, `LUCKY` (slipped out early but landed inside), `never lifted`, `dropped before release`, or `missed`. A learner optimizes whatever you reward, so the reward must not count fumbles as wins.
- **Hand-tuning is brittle.** Each fix I found by hand worked in a narrow window: gripper opening 0.45 worked, but 0.4 and 0.5 did not; changing the grasp height by 4 mm broke the grasp. Under realistic variation, the hand-tuned recipe fell from 77% to 33–53%.
- **Learning plus randomization is sturdier.** With the full-strength grip, the learned recipe varied by about 9 points between machines (within the noise of 100 trials) and the hand-tuned one by 20. With the gentle grip, both machines agree within 3 points, and the learned settings' advantage shrinks to 3–6 points; their clearest win is lifting cork 1, which no hand-tuned setting managed.
- **Wider is not always better.** Three learned settings sat at the edge of their allowed ranges, so I widened the ranges. With the same training budget the result got worse (64/100 instead of 86/100): a bigger search space needs more attempts.
- **Changing masses at run time needs `mj_setConst`.** Without it, MuJoCo keeps constants calculated from the old masses and the simulation blew up in 6 of 10 attempts.

## How it works

1. **Inverse kinematics** (damped least squares) finds the joint angles that place the point between the gripper's jaws at a target, with a chosen tilt and jaw direction.
2. **A scripted sequence** runs the pick: approach, reach, close with a limited squeeze, lift, carry over basket 3, lower, release.
3. **A Gymnasium environment** (`grasp_env.py`) turns that into a one-decision task. The agent sees the cap's position and orientation, chooses four settings (tilt, jaw direction, grasp height, gripper opening), the script runs once, and the honest check scores it.
4. **PPO** (Stable-Baselines3) learns the settings over 8,192 attempts, which took about 10 minutes on a MacBook Pro. Each episode is a single decision, so `gamma=0`.

## Running it

```bash
pip install mujoco gymnasium stable-baselines3
mjpython pick_place.py        # watch one pick in the viewer (macOS needs mjpython)
python train_grasp.py         # train the grasp settings (~10 min)
python evaluate_grasp.py      # compare hand-tuned vs learned on 100 unseen attempts
mjpython watch_grasp.py       # watch the learned grasp on 5 unseen attempts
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
| `watch_grasp.py` | The learned grasp in the viewer, on randomized attempts |
| `arm_poses.py` | Early test drive of the arm's joints |

## Balls and bin capacity

Basket 1 held four 6 cm balls. The gripper could not pick them, and the reason turned out to be the bin, not the grasp.

**Why it fails.** Four 6 cm balls cannot sit side by side on a 9.8 cm floor, so they stack, and every ball ends up pressed against a wall. A two-finger grip must close around a ball's widest point, which sits about 2 cm below the rim, right where the ball touches the wall. There is no gap for a jaw. Worse, the jaws often caught the ball **and the basket wall together and lifted the whole basket**, which my "lifted" check counted as a success until I added a check that the source basket stays down.

**What I tried, on the top ball (10 attempts per setting):**

| Approach | Best result |
|---|---|
| 8 jaw directions, tilts and openings, 4 balls | 0/10 (0 of 80 overall) |
| Choosing the easier of the two top balls | 3/10 |
| Pushing the ball first (singulation), then grasping | 4/10; pushes moved balls unpredictably |

**Fill level vs. pickability**, measured in the twin:

| Balls in basket 1 | Result |
|---|---|
| 4 (original) | 0 of 80 attempts on the top ball |
| 3 | 0 of 60: the third ball always sits on top, wedged against the walls |
| 2 | both rest on the floor in opposite corners; **10/10 for each ball**, but only with the right jaw direction for its corner |
| 1 | 10/10 |

**Decision:** remove the two red balls (the ones that ended up on top), so basket 1 holds two blue balls. This mirrors warehouse slotting: a location's capacity depends on item size versus bin size, and here 9.8 cm bins hold at most two 6 cm balls if they are to stay pickable.

## Trade-offs

| Decision | Gain | Cost |
|---|---|---|
| Two balls per bin instead of four | Every ball pickable | Half the inventory per location, so more frequent refills; the real station must be changed to match the twin |
| Gentle grip (0.5 N·m) | Caps no longer squeezed out of the jaws; 84% → 97% | A weaker hold; below 0.3 N·m caps were never lifted, and heavier items may need more force |
| Narrow search ranges for the learner | Learned in 8,192 attempts | Possibly better settings outside the ranges; widening them cost 22 points with the same budget |
| One fixed recipe for all caps | Simple; 97–100% on corks and shampoo cap | Cannot serve balls: no single jaw direction works for both corners, so the robot must adapt to where each ball sits |
| Strict success checks (no lucky drops, basket must stay down) | Success numbers I can trust, and a reward a learner cannot game | Lower reported numbers; more ways to fail |
| Simulation-only friction and contact settings | Fast, repeatable experiments | Results differ slightly between machines (up to 20 points with the hard grip, 3 with the gentle one) and still need checking on real hardware |

## Limitations and next steps

- The learner chose the **same settings for every attempt**, so it found one robust recipe rather than adapting to each situation.
- The grip force was tuned by hand and tested with the existing model; letting the learner choose it, or retraining with the gentle grip, is untested.
- Only cork caps were trained. The learned settings transfer to the shampoo cap, but not to balls (see above).
- The ball results come from test scripts outside this repo; the "basket stays down" check and the two-ball layout are not in the committed code yet.
- The reward does not penalize **bumping baskets**, which the arm sometimes does.
- Next: one learner for every item, which must choose the jaw direction from where each ball sits; then a full order (two balls from basket 1, one cap from basket 2).
- Later: a camera (iPhone with ArUco markers) to locate items instead of reading their positions from the simulator.

## Related

My first project, [MuJoCo block pushing with RL](https://github.com/jasalazar/mujoco-block-push-rl), covers reward design, domain randomization and memory for a simpler pushing task.
