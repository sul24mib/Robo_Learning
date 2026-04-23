# Robotics Learning — RBE 577

Course projects for **RBE 577: Machine Learning for Robotics** at WPI (Spring 2026).
Author: Sulaiman Moukheiber

This repository collects the work I've done across four projects, moving from
classical regression on robot data, to physics-based learning, to reinforcement
learning, to imitation learning from human demonstrations.

---

## [UR10 Forward-Kinematics Regression](./ur10_forward_kinematics_regression)

Predicting the 6-DoF end-effector pose (x, y, z, rx, ry, rz) of a UR10 arm from
its six joint angles, trained on 100k samples.

- Analytical (normal equation) linear regression
- Mini-batch SGD linear regression
- Sin/cos basis feature expansion (6 → 78 features)
- Multi-Layer Perceptron (6 → 128 → 64 → 6, ReLU, Adam) with a custom weighted
  position/rotation MSE loss
- 3D trajectory visualization of all five models on held-out linear trajectories

See [`ur10_forward_kinematics_regression/README.md`](./ur10_forward_kinematics_regression/README.md)
for setup and how to reproduce the experiments, and `report.pdf` for the writeup.

---

## [Physics-Based Learning for Planar Pushing](./physics_based_planar_pushing)

A hybrid physics + neural-network framework for planar object pushing.

- Rigid-body planar-push physics engine (motion equations + numerical integration)
- Hybrid architecture combining the physics model with learned neural components
- Bidirectional models: forward dynamics prediction and inverse planning
- Full writeup in `report/report.pdf` including mathematical derivations,
  design decisions, and experimental results

See [`physics_based_planar_pushing/src/README.md`](./physics_based_planar_pushing/src/README.md)
for the project structure.

---

## [Policy Gradients on LunarLander-v2](./policy_gradients_lunarlander)

REINFORCE and Advantage Actor-Critic (A2C) implemented from scratch in PyTorch,
with an A3C variant.

- Analytical policy-gradient derivation (LaTeX) in
  `policy_gradient_derivation.pdf`
- Actor / critic networks, rollout collection, advantage estimation, and A2C loss
- Learning-rate and rollout-length tuning
- Reward-history plots and trained-policy rollout videos

See [`policy_gradients_lunarlander/README.md`](./policy_gradients_lunarlander/README.md)
for setup and training instructions.

---

## [Imitation Learning on PickPlaceCan (in progress)](./imitation_learning_pickplacecan)

Image-based Behavior Cloning and Diffusion Policy on a Panda arm in
robosuite/robomimic, trained from 111 keyboard teleop demonstrations on a SLURM
GPU cluster.

**This project is still in progress.** Included so far:

- [`teleop_guide.pdf`](./imitation_learning_pickplacecan/teleop_guide.pdf) — a
  teleoperation operations guide (collection commands, keyboard controls,
  macOS permissions).
- [`MY_NOTES.md`](./imitation_learning_pickplacecan/MY_NOTES.md) — personal notes on
  running teleop collection and converting demos to robomimic format.
- [`EXPERIMENTS.md`](./imitation_learning_pickplacecan/EXPERIMENTS.md) — experiment
  changelog for BC and Diffusion Policy runs (v1 results, v2 hyperparameter
  plan, samples-seen budget analysis).
- [`cluster/`](./imitation_learning_pickplacecan/cluster/) — SLURM scripts for
  training on the university GPU cluster.
- [`training_configs/`](./imitation_learning_pickplacecan/training_configs/) —
  robomimic training configs.

Final results, plots, and the project writeup will be added once the project is
complete.

---

## Tooling

PyTorch · NumPy · scikit-learn · Gym · PyBullet · robosuite · robomimic · MuJoCo ·
Conda · SLURM · LaTeX
