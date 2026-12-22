# Project 2 plan: a picking station digital twin

## Goal

Recreate a small, warehouse-like picking station from my office floor as a MuJoCo digital twin, and have a simulated robot arm pick items from source boxes and place them into a target box, like filling an order. Connect the real world to the twin through my iPhone camera (real-to-sim). Optionally, later, buy a real arm and close the sim-to-real loop.

## Constraints and decisions

- **Equipment:** iPhone 16 Pro Max (has LiDAR), a phone stand, MacBook Pro (Apple Silicon, no NVIDIA GPU), kitchen scale, cardboard boxes, small household items.
- **No physical robot.** The real world flows into the simulation, not the other way, until a real arm is added.
- **Location:** the office floor (clear and available). Keep the station compact, like a picking station, not spread out.
- **Robot model:** the SO-101 arm from MuJoCo Menagerie (`robotstudio_so101`), so a future real SO-101 (about $100–500) would match the simulation. Its `scene_box.xml` is a starting point (box to pick, saved "pickup" keyframe).
- **Items:** small, rigid, simple shapes first (dice, small boxes, bottle caps, a tea box). Grasping irregular objects is hard.
- **Collision shapes:** simple boxes and cylinders sized from tape-measure readings. Scans (Gaussian splats or meshes) are for looks only.
- **Same working style as Project 1:** I write the code; exact file / line / replacement instructions; test before suggesting; predictions before results; one results file per experiment, committed with its code.

## Phases

### Phase 1: Define the task
- 2 source boxes (lids off) and 1 target box, close together on the floor.
- 3–4 item types, 2–3 of each.
- Task: "pick 2 items from box A and 1 from box B, place them in box C".

### Phase 2: Capture the real station (no code)
- Mark each box's corners with painter's tape so the layout can be restored.
- Pick a fixed origin corner; measure each box's outer size, wall height and position relative to it.
- Weigh each item (kitchen scale, grams → kg in the scene).
- Tilt test each item on a piece of the same cardboard, 3 times: slowly tilt until it slides, read the angle with the iPhone Measure app's level. Friction ≈ tan(angle).
- Scan each item (Scaniverse or Polycam, object mode) and the whole station (room/space mode). Check scan sizes against the tape measure.
- Photograph the station from where the phone stand will go.
- Record everything in `measurements.md` (template below).

### Phase 3: Build the twin in MuJoCo
- `station.xml`: floor, the three boxes (each a floor plus four thin walls), items with measured mass and friction, and `<include>` of the SO-101 model.
- Clean scans in Blender (free) if used for looks; export in metres.
- Check in the viewer; compare a top-down render with the real photo.

### Phase 4: Pick and place
1. Scripted controller first: inverse kinematics to reach each item, close the gripper, lift, move, release. Establishes that the twin behaves sensibly.
2. Then learning: imitation learning from scripted demonstrations (LeRobot), later RL fine-tuning. Grasping with RL from scratch is slow on CPU.

### Phase 5: Real-to-sim with the iPhone
- iPhone on the stand, high and angled down, as the Mac's webcam via Continuity Camera (OpenCV `VideoCapture`).
- One-time camera calibration with a printed checkerboard (needed if using the 0.5× ultra-wide lens).
- Print ArUco markers; stick one on each box and item. OpenCV detects their positions.
- Feed detected positions into the twin, so the simulated robot plans picks for the real layout.
- Demo: real floor and twin side by side.

### Phase 6 (optional): Real arm
- SO-101 kit; LeRobot for teleoperation, data collection and imitation learning. The same twin becomes a sim-to-real experiment.

## measurements.md template

| Item | Size (cm) | Weight (g) | Tilt angles (°) | Friction ≈ tan(mean angle) |
| --- | --- | --- | --- | --- |
| | | | | |

| Box | Outer size L × W × H (cm) | Position of centre from origin x, y (cm) |
| --- | --- | --- |
| A (source) | | |
| B (source) | | |
| C (target) | | |

## First session checklist

- [ ] Pick items and boxes
- [ ] Set up and tape the station; choose the origin corner
- [ ] Measure boxes and positions
- [ ] Weigh items
- [ ] Tilt test each item (3×)
- [ ] Scan items and station
- [ ] Photograph the station from the stand position
- [ ] Fill in `measurements.md`
