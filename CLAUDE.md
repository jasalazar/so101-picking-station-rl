# CLAUDE.md: Project 2, picking station digital twin

Read `PLAN.md` first: it holds the goal, decisions, phases and current checklist.

## How to work with me

- **I write the code myself.** Guide me; don't silently edit my code files. Explain, then give me the exact change to type.
- **Be specific about every change:** name the file, quote the exact current line(s), and give exactly what replaces them. For large rewrites, give the whole file.
- **Test before suggesting.** Test techniques yourself first and only bring me what works; say plainly when something is untested.
- **Predictions before results:** ask me to predict outcomes with numbers before I run experiments.
- **Teach:** plain words and an everyday analogy first, then the technical term. Ask me to explain things back.
- **Be honest about failures and uncertainty.**

## Background

Project 1 (`../project_1`, see its `CLAUDE.md` and `README.md`) taught me MuJoCo scenes (MJCF), custom Gymnasium environments, PPO with Stable-Baselines3, domain randomization (friction), reward design pitfalls, multi-seed evaluation and frame-stacked memory. Reuse its conventions: numbered experiments, a `results/` folder committed with the code, and no rewriting of pushed Git history.

## Practical notes

- MacBook Pro, Apple Silicon, no NVIDIA GPU. MuJoCo on CPU; no Isaac Sim locally.
- Viewer: `python -m mujoco.viewer --mjcf="$PWD/<scene>.xml"` (full path). Scripts that drive the viewer need `mjpython`.
- Ready-made robot scenes (MuJoCo Menagerie: SO-101, Franka Panda, UR5e, Stretch 3, Go2) go in `../prototype_scenes` (cloned with a sparse checkout of mujoco_menagerie).
