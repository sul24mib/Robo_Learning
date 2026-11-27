# Robot Learning

This repository brings together four projects that explore different approaches to robot learning:

- **Kinematics:** predict a UR10 arm’s end-effector pose from its joint angles.
- **Physics-based learning:** combine rigid-body dynamics with learned models for planar pushing.
- **Reinforcement learning:** train policy-gradient agents to control LunarLander.
- **Imitation learning:** train robot-manipulation policies from human demonstrations.

The sections below describe each project, its methods, and its results.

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
