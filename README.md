# Robot Learning

This repository brings together four projects exploring complementary approaches to learning and control in robotics:

- **Kinematics:** predict a UR10 arm’s end-effector pose from its joint angles.
- **Physics-based learning:** combine rigid-body dynamics with learned models for planar pushing.
- **Reinforcement learning:** train policy-gradient agents to control LunarLander.
- **Imitation learning:** train robot-manipulation policies from human demonstrations.

The sections below summarize each project’s methods and link to its code, experiments, and supporting materials.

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


## [Policy Gradients on LunarLander](./policy_gradients_lunarlander)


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


## [Imitation Learning on PickPlaceCan](./imitation_learning_pickplacecan)


Train image-based Behavior Cloning and Diffusion Policy on a Panda arm with robosuite and robomimic, using 111 keyboard teleoperation demonstrations on a SLURM cluster.

See [`imitation_learning_pickplacecan/README.md`](./imitation_learning_pickplacecan/README.md) for setup and training details.
