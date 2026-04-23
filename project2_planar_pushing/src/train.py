import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from helpers.config import load_config
from helpers.utils import load_data, prepare_dataloader
from lib.models import PushPlanner
from lib.physics import predict_physics_batch
from tqdm import tqdm


def train_nn_model(model_type, config, dataloader, num_epochs):
    import copy
    cfg = copy.deepcopy(config)
    cfg.model["network"]["type"] = model_type
    planner = PushPlanner(cfg.model, cfg.physics_sampling)
    losses = []
    for epoch in tqdm(range(num_epochs), desc=f"Training {model_type}"):
        loss = planner.train_epoch(dataloader)
        losses.append(loss)
    return planner, losses


def main():
    config = load_config("config/default.yaml")
    x_data, y_data = load_data(config)
    dataloader = prepare_dataloader(x_data, y_data, config)
    device = config.get_device()
    num_epochs = config.training["num_epochs"]

    os.makedirs("results", exist_ok=True)

    # --- Physics baseline (no training needed) ---
    print("Running physics baseline...")
    physics_preds = predict_physics_batch(x_data, config)
    physics_mse = np.mean((physics_preds - y_data) ** 2)
    print(f"Physics model MSE: {physics_mse:.6f}")

    # --- Train NNModel ---
    print("\nTraining NNModel...")
    nn_planner, nn_losses = train_nn_model("NNModel", config, dataloader, num_epochs)

    # --- Train NNPhysicsModel ---
    print("\nTraining NNPhysicsModel...")
    hybrid_planner, hybrid_losses = train_nn_model("NNPhysicsModel", config, dataloader, num_epochs)

    # --- Plot training curves ---
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, num_epochs + 1), nn_losses, label="NNModel")
    plt.plot(range(1, num_epochs + 1), hybrid_losses, label="NNPhysicsModel")
    plt.axhline(y=physics_mse, color="r", linestyle="--", label=f"Physics baseline ({physics_mse:.4f})")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Training Curves - All Models")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("results/training_curves.png", dpi=150)
    plt.close()
    print("\nSaved results/training_curves.png")

    # --- Get final predictions from all models ---
    x_tensor = torch.FloatTensor(x_data).to(device)
    with torch.no_grad():
        nn_preds = nn_planner.forward_model(x_tensor).cpu().numpy()
        hybrid_preds = hybrid_planner.forward_model(x_tensor).cpu().numpy()

    nn_mse = np.mean((nn_preds - y_data) ** 2)
    hybrid_mse = np.mean((hybrid_preds - y_data) ** 2)
    print(f"\nFinal MSE - Physics: {physics_mse:.6f}, NN: {nn_mse:.6f}, Hybrid: {hybrid_mse:.6f}")

    # --- Plot predictions vs ground truth ---
    labels = ["x", "y", "theta"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for col in range(3):
        ax = axes[col]
        gt = y_data[:, col]
        ax.scatter(gt, physics_preds[:, col], alpha=0.3, s=10, label="Physics")
        ax.scatter(gt, nn_preds[:, col], alpha=0.3, s=10, label="NNModel")
        ax.scatter(gt, hybrid_preds[:, col], alpha=0.3, s=10, label="NNPhysicsModel")

        lo = min(gt.min(), physics_preds[:, col].min(), nn_preds[:, col].min(), hybrid_preds[:, col].min())
        hi = max(gt.max(), physics_preds[:, col].max(), nn_preds[:, col].max(), hybrid_preds[:, col].max())
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1, label="Perfect")

        ax.set_xlabel(f"Ground Truth {labels[col]}")
        ax.set_ylabel(f"Predicted {labels[col]}")
        ax.set_title(f"{labels[col]} predictions")
        ax.legend(fontsize=8)
        ax.grid(True)

    fig.suptitle("Predictions vs Ground Truth", fontsize=14)
    plt.tight_layout()
    plt.savefig("results/predictions.png", dpi=150)
    plt.close()
    print("Saved results/predictions.png")

    # --- Plot sequential push trajectory (5-10 consecutive pushes) ---
    num_pushes = 10
    idx = np.random.choice(len(x_data), num_pushes, replace=False)

    # accumulate positions: each push gives a delta, add to current position
    gt_traj = np.zeros((num_pushes + 1, 2))
    phys_traj = np.zeros((num_pushes + 1, 2))
    nn_traj = np.zeros((num_pushes + 1, 2))
    hybrid_traj = np.zeros((num_pushes + 1, 2))

    for step, i in enumerate(idx):
        gt_traj[step + 1] = gt_traj[step] + y_data[i, :2]
        phys_traj[step + 1] = phys_traj[step] + physics_preds[i, :2]
        nn_traj[step + 1] = nn_traj[step] + nn_preds[i, :2]
        hybrid_traj[step + 1] = hybrid_traj[step] + hybrid_preds[i, :2]

    plt.figure(figsize=(8, 8))
    plt.plot(gt_traj[:, 0], gt_traj[:, 1], "k-o", label="Ground Truth", markersize=5)
    plt.plot(phys_traj[:, 0], phys_traj[:, 1], "r--s", label="Physics", markersize=5)
    plt.plot(nn_traj[:, 0], nn_traj[:, 1], "b--^", label="NNModel", markersize=5)
    plt.plot(hybrid_traj[:, 0], hybrid_traj[:, 1], "g--d", label="NNPhysicsModel", markersize=5)
    plt.plot(0, 0, "kx", markersize=10)
    plt.xlabel("x position")
    plt.ylabel("y position")
    plt.title(f"Cumulative Trajectory ({num_pushes} Sequential Pushes)")
    plt.legend()
    plt.grid(True)
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig("results/trajectory.png", dpi=150)
    plt.close()
    print("Saved results/trajectory.png")

    # --- Print summary ---
    print("\n=== Summary ===")
    print(f"Physics Model MSE:       {physics_mse:.6f}")
    print(f"NNModel MSE:             {nn_mse:.6f}")
    print(f"NNPhysicsModel MSE:      {hybrid_mse:.6f}")


if __name__ == "__main__":
    main()
