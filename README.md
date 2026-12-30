# SO-101 Picking Station: Digital Twin + Learned Grasping

A MuJoCo digital twin of a real picking station in my office: an SO-101 robot arm picks caps and balls from two baskets and places them in a third.

- **One cork cap:** a scripted pick-and-place succeeded only 33–53% of the time under realistic variation. Reinforcement learning raised that to 77–86%, and limiting the gripper's squeeze, a fix I found by watching failures in the viewer, brought it to **94–97%**.
- **Six items, one learner:** one fixed grasp recipe succeeds 191 of 300 times, because it cannot pick balls at all. A learner that adapts its jaw angle and grasp depth to each item succeeds **268–280 of 300 (89–93%)**.
- **Full orders:** one cap and two balls into the outbound basket, with up to 3 tries per item. **46 of 50 orders complete (92%)** on my Mac, up from 33 at the start of this stage.

![The simulated station](station_render.png)

## The station

Everything was measured by hand from the real setup:

- **3 baskets** (9.8 cm square base, 11.8 cm square top, 8 cm tall), positioned from tape-measure readings
- **Items:** 3 cork caps (7, 9 and 10 g) and a shampoo cap in basket 2; 2 balls (5 g each) in basket 1, originally 4 (see [Balls and bin capacity](#balls-and-bin-capacity))
- **Friction** from tilt tests: raise a surface until the item slides, then friction ≈ tan(angle). For example, cork on its side slid at 25°, giving 0.47
- **Robot:** the SO-101 arm from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), placed at its real position

## Results, stage 1: one cork cap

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

## Results, stage 2: six items, one learner

Each attempt now picks a random item: any of the 3 corks, the shampoo cap, or one of the 2 balls. Tested on 50 unseen attempts per item:

| Item | Fixed cork recipe (my Mac) | **Learner (my Mac)** | Fixed cork recipe (Linux) | **Learner (Linux)** |
|---|---|---|---|---|
| cork 1 | 47 | **50** | 47 | **50** |
| cork 2 | 47 | **45** | 48 | **50** |
| cork 3 | 49 | **50** | 47 | **50** |
| shampoo cap | 48 | **39** | 48 | **45** |
| ball, −x/−y corner | 0 | **37** | 0 | **41** |
| ball, +x/+y corner | 0 | **47** | 0 | **44** |
| **Total (of 300)** | 191 | **268** | 190 | **280** |

The learner chooses clearly different settings per item. For caps it closes the jaws right at the cap's top; for balls it goes 3.5 cm below the top, past their widest point, opens wide, and turns the jaws to suit each ball's corner (about 0° for one, −90° for the other). The fixed recipe gets 0 on both balls.

How the learner improved (shampoo cap out of 50, total out of 300):

| Version | Mac | Linux |
|---|---|---|
| Sees item position and orientation | – | 16, 259 |
| + item size | 21, 263 | 33, 276 |
| + grasp depth measured from the item's top | **39, 268** | **45, 280** |

A fixed recipe still beats the learner on the shampoo cap (48 vs 39–45). The learner's win is the balls, which no single setting can pick.

These stage 2 numbers were measured with the earlier setting ranges (opening up to 0.9, depth up to 3.5 cm), in commit `6594422`. Stage 3 widened the ranges, and the single-item learner in `train_grasp.py` does worse with them for the same training budget.

## Results, stage 3: full orders

An order is a random cap from basket 2, then both balls from basket 1, all into basket 3, with up to 3 tries per item. An order fails when an item runs out of tries or ends up out of reach. Tested on 50 unseen orders:

| Version | Orders completed |
|---|---|
| Learner from stage 2, cap first | 33/50 |
| Same, balls first | 24/50 |
| Trained inside full orders (dials) | 37/50 |
| + half the training orders start partway through | 35/50 |
| **+ settings chosen from a menu** | **43/50 and 41/50 (Linux); 46/50 (my Mac)** |

With the menu learner on my Mac: caps placed 50 of 50 times, ball attempts 96 of 120 (80%, including retries), 3.4 attempts per order on average (3 is the minimum). **All 4 failed orders stopped at the second ball**, once it is alone in basket 1.

`record_order.py` records the first 3 evaluation orders. Orders 1 and 3 complete; order 2 fails at that last ball, which isn't lifted in any of its three tries. I kept it in the video because it is the real failure that remains.

## What I learned

- **Watching found what counting couldn't.** In the viewer, I saw a cap squeezed so hard it shot out of the jaws. The gripper is a position servo, so once the jaws touch the cap it pushes at full force. Capping the force lifted the hand-tuned settings from 33–53% to 91–94%. The learner could never have found this in 8,192 attempts, because grip force wasn't one of the settings it was allowed to change: what you let a learner control matters as much as how long you train it.
- **One success proves little.** The same code, scene and robot model succeeded on one machine and failed on another, because tiny rounding differences grow during contact-heavy moments like a grasp. From then on I measured success rates over many randomized attempts.
- **An honest success check matters.** My first check counted a cap that slipped out of the gripper and happened to land in the target basket as a success. The final check labels every attempt: `SUCCESS`, `LUCKY` (slipped out early but landed inside), `never lifted`, `dropped before release`, or `missed`. A learner optimizes whatever you reward, so the reward must not count fumbles as wins.
- **Hand-tuning is brittle.** Each fix I found by hand worked in a narrow window: gripper opening 0.45 worked, but 0.4 and 0.5 did not; changing the grasp height by 4 mm broke the grasp. Under realistic variation, the hand-tuned recipe fell from 77% to 33–53%.
- **Learning plus randomization is sturdier.** With the full-strength grip, the learned recipe varied by about 9 points between machines (within the noise of 100 trials) and the hand-tuned one by 20. With the gentle grip, both machines agree within 3 points, and the learned settings' advantage shrinks to 3–6 points; their clearest win is lifting cork 1, which no hand-tuned setting managed.
- **Wider is not always better.** Three learned settings sat at the edge of their allowed ranges, so I widened the ranges. With the same training budget the result got worse (64/100 instead of 86/100): a bigger search space needs more attempts.
- **Make settings mean the same thing for every item.** The learner's grasp height was measured from the floor, so "3.1 cm" meant "near the top" for the short shampoo cap but "the middle" for a cork. It found one height that suited the corks and missed the shampoo cap, even though it could see each item's size. Measuring the height from each item's top took the shampoo cap from 21 to 39 (Mac) and 33 to 45 (Linux). Measuring positions from each item's own basket follows the same idea.
- **Probe the policy before fixing it.** Feeding the trained learner made-up observations showed that it chose the jaw direction from the item's position: the shampoo cap sits in the same corner of its basket as one ball does in basket 1, and got that ball's −90°. Shuffling which item starts where fixed that coincidence, but not the failures, because the real problem was the height. I only found that by checking all four settings, not just one.
- **Retries only help when failures are random.** The order failures were systematic: in nearly the same situation the learner made the same choice and failed again. Letting retries sample other settings didn't help (33 of 50 either way), because those were the learner's exploratory settings, which mostly fail. A safety stop (let go when the basket starts to rise) lowered completed orders from 33 to 26 of 50, and both together to 18.
- **A dial can average two good answers into a bad one.** For the lone ball, jaws at about 0° work in some positions and −90° in others. Choosing on a continuous dial, the learner drifted between them, to about −45°, which suits neither. Letting it choose from a menu of options removed the in-between choice and took full orders from 37 to 41–46 of 50.
- **Twenty trials can mislead.** One fixed ball setting scored 20 of 20 on the lone ball, then 73 of 100 on a bigger test.
- **Changing masses at run time needs `mj_setConst`.** Without it, MuJoCo keeps constants calculated from the old masses and the simulation blew up in 6 of 10 attempts.

## How it works

1. **Inverse kinematics** (damped least squares) finds the joint angles that place the point between the gripper's jaws at a target, with a chosen tilt and jaw direction.
2. **A scripted sequence** runs the pick: approach, reach, close with a limited squeeze, lift, carry over basket 3, lower, release.
3. **A Gymnasium environment** (`grasp_env.py`) turns that into a one-decision task. Each episode picks a random item. The agent sees the item's position relative to its own basket, its orientation, whether it is a ball, and its size. It chooses four settings: tilt, jaw direction (−90° to 90°), how far below the item's top to close the jaws, and gripper opening. The script runs once, and the honest check scores it, including a check that the source basket stays down.
4. **PPO** (Stable-Baselines3) learns the settings over 16,384 attempts, which took about 17 minutes on a MacBook Pro. Each episode is a single decision, so `gamma=0`.
5. **Full orders** (`order_env.py`): each episode is a whole order, and each step is one grasp attempt on the current item. Half the training orders start partway through, with earlier items already in basket 3 and the remaining ball scattered the way real picks knock it around. `order_env_menu.py` turns the four settings into a menu: 3 tilts, 9 jaw directions, 10 depths and 8 openings. PPO trains over 49,152 attempts, about 54 minutes on a MacBook Pro.

## Running it

```bash
pip install mujoco gymnasium stable-baselines3
mjpython pick_place.py        # watch one pick in the viewer (macOS needs mjpython)
python train_grasp.py         # train the grasp settings for all six items (~17 min)
python evaluate_items.py      # fixed recipe vs learner, 50 unseen attempts per item
python evaluate_grasp.py      # hand-tuned vs learner on one item, 100 unseen attempts
mjpython watch_grasp.py       # watch the learner on 5 unseen attempts
python record_grasp.py        # record those 5 attempts as a square MP4 video
python train_order.py         # train the full-order learner (~1 hour)
python evaluate_orders.py     # 50 unseen orders
mjpython watch_order.py       # watch 3 orders in the viewer
python record_order.py        # record those 3 orders as a square MP4 video
```

## Files

| File | Purpose |
|---|---|
| `station.xml` | The scene: floor, walls, baskets, items, robot mount |
| `robot/` | SO-101 model from MuJoCo Menagerie (Apache 2.0) |
| `pick_place.py` | One scripted pick-and-place in the viewer, with outcome labels |
| `grasp_env.py` | Gymnasium environment with domain randomization |
| `train_grasp.py` | PPO training with progress reports |
| `evaluate_items.py` | Fixed recipe vs learner, item by item |
| `evaluate_grasp.py` | Hand-tuned vs learner on one item |
| `watch_grasp.py` | The learner in the viewer, on randomized attempts |
| `record_grasp.py` | The same attempts recorded as a 1080 × 1080 video |
| `order_env.py` | Full orders: a cap and two balls, up to 3 tries per item |
| `order_env_menu.py` | The same orders, with settings chosen from a menu |
| `train_order.py` | PPO training on full orders, with order completion reports |
| `evaluate_orders.py` | 50 unseen orders: completion rate and where failures stop |
| `watch_order.py` | Full orders in the viewer |
| `record_order.py` | Full orders recorded as a 1080 × 1080 video |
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

**Sizing the bin.** I used the twin to look for a basket size that makes balls pickable at least 97% of the time. To close around a ball's widest point, the jaws need about 11.5 cm of free space along their closing direction: 6 cm of ball, about 2.5 cm for the fixed jaw, 2 cm for the moving finger, and some clearance. For each size I searched for the best fixed grasp settings for each ball, then confirmed them on 100 attempts per ball:

| Basket 1 floor | Both balls, drop spread ±0.5 cm | Both balls, drop spread ±1.5 cm |
|---|---|---|
| **9.8 cm (mine)** | **197/200 (98.5%)** | 88.5% |
| 11 cm | – | 89.5% |
| 13 cm | – | 64% |

The 9.8 cm basket reaches the target once the gripper may open to 1.0 and grasp 3.5–4 cm below the ball's top, both just outside what the stage 2 learner was allowed. Bigger baskets made things worse: the balls have room to settle anywhere, and one setting per ball no longer suits them all. 200 trials put the true rate at roughly 96–99%, so this supports the 97% target without proving it.

**Decision:** remove the two red balls (the ones that ended up on top), so basket 1 holds two blue balls. The twin now uses this layout. This mirrors warehouse slotting: a location's capacity depends on item size versus bin size, and here 9.8 cm bins hold at most two 6 cm balls if they are to stay pickable.

## Trade-offs

| Decision | Gain | Cost |
|---|---|---|
| Two balls per bin instead of four | Every ball pickable | Half the inventory per location, so more frequent refills; the real station must be changed to match the twin |
| Gentle grip (0.5 N·m) | Caps no longer squeezed out of the jaws; 84% → 97% | A weaker hold; below 0.3 N·m caps were never lifted, and heavier items may need more force |
| Narrow search ranges for the learner | Learned in 8,192 attempts | Possibly better settings outside the ranges; widening them cost 22 points with the same budget |
| One learner for all six items | Balls go from 0 to 37–47 of 50; total 191 → 268–280 of 300 | The shampoo cap does worse than with the fixed recipe (39–45 vs 48); twice the training (16,384 attempts) |
| Grasp depth measured from each item's top | Shampoo cap 21 → 39 (Mac); corks near perfect | Balls slightly lower than before; the learner's ball depth sits at the edge of its range |
| Settings chosen from a menu instead of dials | No averaging between two good choices; full orders 37 → 41–46 of 50 | Only the listed values are possible, so a better value between two entries is out of reach |
| Wider ranges (opening up to 1.4, depth up to 4.5 cm) | Room for the wide, deep grasps balls need | The single-item dial learner does worse with them for the same training budget |
| Strict success checks (no lucky drops, basket must stay down) | Success numbers I can trust, and a reward a learner cannot game | Lower reported numbers; more ways to fail |
| Simulation-only friction and contact settings | Fast, repeatable experiments | Results differ slightly between machines (up to 20 points with the hard grip, 3 with the gentle one) and still need checking on real hardware |

## Limitations and next steps

- **The lone second ball** causes almost every failed order. A fixed setting gets it 73% of the time, so the learner still has room to improve there.
- The single-item learner (`train_grasp.py`) still uses dials, and does worse with the wider ranges; the menu change has only been applied to orders.
- The grip force (0.5 N·m) was tuned by hand; letting the learner choose it is untested.
- The reward does not penalize **bumping baskets** sideways, which the arm sometimes does.
- Later: a camera (iPhone with ArUco markers) to locate items instead of reading their positions from the simulator.

## Related

My first project, [MuJoCo block pushing with RL](https://github.com/jasalazar/mujoco-block-push-rl), covers reward design, domain randomization and memory for a simpler pushing task.
