# Robotics Learning — RBE 577

Course projects for **RBE 577: Machine Learning for Robotics** at WPI (Spring 2026).
Author: Sulaiman Moukheiber

This repository collects the work I've done across four projects, moving from
classical regression on robot data, to physics-based learning, to reinforcement
learning, to imitation learning from human demonstrations.

---

## [Project 1 — UR10 Forward-Kinematics Regression](./project1_ur10_regression)

Predicting the 6-DoF end-effector pose (x, y, z, rx, ry, rz) of a UR10 arm from
its six joint angles, trained on 100k samples.

- Analytical (normal equation) linear regression
- Mini-batch SGD linear regression
- Sin/cos basis feature expansion (6 → 78 features)
- Multi-Layer Perceptron (6 → 128 → 64 → 6, ReLU, Adam) with a custom weighted
  position/rotation MSE loss
- 3D trajectory visualization of all five models on held-out linear trajectories

See [`project1_ur10_regression/README.md`](./project1_ur10_regression/README.md)
for setup and how to reproduce the experiments, and `report.pdf` for the writeup.

---

## [Project 2 — Physics-Based Learning for Planar Pushing](./project2_planar_pushing)

A hybrid physics + neural-network framework for planar object pushing.

- Rigid-body planar-push physics engine (motion equations + numerical integration)
- Hybrid architecture combining the physics model with learned neural components
- Bidirectional models: forward dynamics prediction and inverse planning
- Full writeup in `report/report.pdf` including mathematical derivations,
  design decisions, and experimental results

See [`project2_planar_pushing/src/README.md`](./project2_planar_pushing/src/README.md)
for the project structure.

---

## [Project 3 — Policy Gradients on LunarLander-v2](./project3_policy_gradients)

REINFORCE and Advantage Actor-Critic (A2C) implemented from scratch in PyTorch,
with an A3C variant.

- Analytical policy-gradient derivation (LaTeX) in
  `policy_gradient_derivation.pdf`
- Actor / critic networks, rollout collection, advantage estimation, and A2C loss
- Learning-rate and rollout-length tuning
- Reward-history plots and trained-policy rollout videos

See [`project3_policy_gradients/README.md`](./project3_policy_gradients/README.md)
for setup and training instructions.

---

## [Project 4 — Imitation Learning on PickPlaceCan (in progress)](./project4_imitation_learning)

Image-based Behavior Cloning and Diffusion Policy on a Panda arm in
robosuite/robomimic, trained from 111 keyboard teleop demonstrations on a SLURM
GPU cluster.

**This project is still in progress.** Included so far:

- [`teleop_guide.pdf`](./project4_imitation_learning/teleop_guide.pdf) — a
  teleoperation operations guide (collection commands, keyboard controls,
  macOS permissions).
- [`MY_NOTES.md`](./project4_imitation_learning/MY_NOTES.md) — personal notes on
  running teleop collection and converting demos to robomimic format.
- [`EXPERIMENTS.md`](./project4_imitation_learning/EXPERIMENTS.md) — experiment
  changelog for BC and Diffusion Policy runs (v1 results, v2 hyperparameter
  plan, samples-seen budget analysis).
- [`cluster/`](./project4_imitation_learning/cluster/) — SLURM scripts for
  training on the university GPU cluster.
- [`training_configs/`](./project4_imitation_learning/training_configs/) —
  robomimic training configs.

Final results, plots, and the project writeup will be added once the project is
complete.

---

## Tooling

PyTorch · NumPy · scikit-learn · Gym · PyBullet · robosuite · robomimic · MuJoCo ·
Conda · SLURM · LaTeX
