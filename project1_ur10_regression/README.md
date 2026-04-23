# RBE 577 Project 1 — Joint Effort: Predicting the Pose

## Overview
Regression models for predicting UR10 robot end-effector pose (x, y, z, rx, ry, rz) from joint angles (θ1–θ6).

Models implemented:
- Analytical (closed-form) Linear Regression
- SGD (mini-batch gradient descent) Linear Regression
- Feature-Engineered versions of both linear models (sin/cos basis expansion)
- Multi-Layer Perceptron (MLP) neural network

## Environment Setup

```bash
conda create -n ml_env python=3.8.10 -y
conda activate ml_env
pip install -r requirements.txt
```

## Running the Experiments

```bash
conda activate ml_env
python run_experiments.py
```

This single script runs all experiments and saves all plots to `./plots/`:
- Train/test MSE vs N for all 4 linear models (raw and FE, analytic and SGD)
- Position, rotation, and combined error vs N for all 4 linear models
- MLP hyperparameter tuning plot (LR sweep)
- MLP train/val loss vs epoch
- MLP validation metrics vs epoch
- 3D trajectory visualisations for all 5 models on `ur10_linear_dataset.csv`

## Running Individual Models

```bash
python lin_regression_analytic.py   # trains analytic model, shows trajectory
python lin_regression_sgd.py        # trains SGD model, shows trajectory
python nn_regression.py             # trains MLP, shows trajectory
```

## Key Files

| File | Description |
|---|---|
| `run_experiments.py` | Master script — runs everything, saves all plots |
| `lin_regression_analytic.py` | Analytical (normal equation) linear regression |
| `lin_regression_sgd.py` | Mini-batch SGD linear regression |
| `feature_engineering.py` | Sin/cos basis function expansion (6 → 78 features) |
| `nn_regression.py` | MLP (6→128→64→6, ReLU, Adam) |
| `datasets.py` | Dataset loading and 80/20 split |
| `visualizer.py` | 3D trajectory visualisation |
| `helpers/metrics.py` | Position, rotation, combined error |
| `helpers/loss.py` | Custom weighted MSE loss for MLP |
| `data/ur10_dataset.csv` | 100,000 training samples |
| `data/ur10_linear_dataset.csv` | 100 linear trajectory samples for evaluation |

## Outputs

All plots are saved to `./plots/`. Upload the entire `plots/` folder to Overleaf alongside `report.tex`.
