import matplotlib
matplotlib.use('Agg')  # Must be before pyplot import.
# With Agg, plt.show() in visualizer.py becomes a no-op so the figure
# persists and we can call plt.savefig() here without modifying visualizer.py.

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# Local project imports
from datasets import prepare_dataset
from helpers.metrics import (
    compute_mse,
    compute_position_error,
    compute_rotation_error,
    compute_combined_error,
)
from feature_engineering import engineer_features
from lin_regression_analytic import AnalyticalLinearRegression
from lin_regression_sgd import SGDLinearRegression
from nn_regression import MLP
from visualizer import plot_linear_trajectory


NS = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 80000]

def to_numpy(x):
    return x.values if hasattr(x, "values") else x

def fit_predict_analytic(Xtr, ytr, Xte):
    m = AnalyticalLinearRegression()
    m.fit(Xtr, ytr)
    return m.predict(Xtr), m.predict(Xte)

def fit_predict_sgd(Xtr, ytr, Xte, lr=0.01, batch_size=32, epochs=100):
    m = SGDLinearRegression(learning_rate=lr)
    m.fit(Xtr, ytr, batch_size=batch_size, epochs=epochs)
    return m.predict(Xtr), m.predict(Xte)

def fit_predict_mlp(Xtr, ytr, Xte):
    """Satisfies Section 3.3 MLP deliverables"""
    model = MLP(input_size=Xtr.shape[1])
    model.fit(Xtr, ytr, epochs=30, batch_size=32, lr=0.001)
    return model.predict(Xtr), model.predict(Xte)

def run_curve(X_train, y_train, X_test, y_test, model_kind):
    rng = np.random.default_rng(42)
    results = {k: ([], []) for k in ["mse", "pos", "rot", "comb"]}

    for N in NS:
        Nn = min(N, X_train.shape[0])
        idx = rng.choice(X_train.shape[0], size=Nn, replace=False)
        Xn, yn = X_train[idx], y_train[idx]

        if model_kind == "analytic":
            pred_tr, pred_te = fit_predict_analytic(Xn, yn, X_test)
        elif model_kind == "sgd":
            pred_tr, pred_te = fit_predict_sgd(Xn, yn, X_test)
        elif model_kind == "mlp":
            pred_tr, pred_te = fit_predict_mlp(Xn, yn, X_test)

        for m_name, func in [("mse", compute_mse), ("pos", compute_position_error),
                              ("rot", compute_rotation_error), ("comb", compute_combined_error)]:
            results[m_name][0].append(func(pred_tr, yn))
            results[m_name][1].append(func(pred_te, y_test))

    return {k: (np.array(v[0]), np.array(v[1])) for k, v in results.items()}

def save_plot(ns, train_vals, test_vals, title, ylabel, outpath, logy=True):
    plt.figure()
    plt.plot(ns, train_vals, marker="o", label="train")
    plt.plot(ns, test_vals, marker="o", label="test")
    plt.xscale("log")
    if logy: plt.yscale("log")
    plt.xlabel("N (log scale)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

def plot_hyperparameter_tuning(X, y):
    """Satisfies Deliverable 3.3.1: Hyperparameter vs Training/Validation error"""
    lrs = [0.1, 0.01, 0.001, 0.0001]
    train_losses = []
    val_losses = []
    # Protocol: 70% train, 10% val, 20% test
    # Since X is already 80% (train+val), 12.5% of that 80% equals 10% total.
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.125, random_state=42)

    for lr in lrs:
        model = MLP(input_size=X.shape[1])
        model.fit(X_train, y_train, lr=lr, epochs=15)
        train_preds = model.predict(X_train)
        val_preds = model.predict(X_val)
        train_losses.append(compute_mse(train_preds, y_train))
        val_losses.append(compute_mse(val_preds, y_val))

    plt.figure()
    plt.plot(lrs, train_losses, marker='o', label='Train MSE')
    plt.plot(lrs, val_losses, marker='s', label='Validation MSE')
    plt.xscale('log')
    plt.xlabel('Learning Rate')
    plt.ylabel('MSE')
    plt.title('Hyperparameter Tuning: LR vs Train/Validation Error')
    plt.legend()
    plt.tight_layout()
    plt.savefig('plots/mlp_hyperparameter_tuning.png')
    plt.close()

def save_all_metric_plots(prefix, model_name, out_dict):
    metrics = [("mse", "MSE"), ("pos", "Position"), ("rot", "Rotation"), ("comb", "Combined")]
    for key, label in metrics:
        save_plot(NS, *out_dict[key], f"{model_name.upper()} ({prefix.upper()})",
                  f"{label} Error", f"plots/{model_name}_{prefix}_{key}_vs_N.png")

def run_mlp_epoch_tracking(X_train, y_train):
    """Train MLP with validation tracking; save Section 3.3 Deliverable 2 & 3 plots."""
    # 87.5% of the 80% training split = 70% of total; 12.5% = 10% of total
    X_t, X_v, y_t, y_v = train_test_split(X_train, y_train, test_size=0.125, random_state=42)
    model = MLP(input_size=X_t.shape[1])
    model.fit(X_t, y_t, epochs=50, batch_size=32, lr=0.001, X_val=X_v, y_val=y_v)
    h = model.history
    ep = range(1, len(h["train_loss"]) + 1)

    # Deliverable 2: train vs validation loss per epoch
    plt.figure()
    plt.plot(ep, h["train_loss"], label="Train Loss")
    plt.plot(ep, h["val_loss"],   label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("MLP: Train vs Validation Loss per Epoch (lr=0.001)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/mlp_loss_vs_epoch.png")
    plt.close()

    # Deliverable 3: all three metrics per epoch
    plt.figure()
    plt.plot(ep, h["val_pos"],  label="Position Error")
    plt.plot(ep, h["val_rot"],  label="Rotation Error")
    plt.plot(ep, h["val_comb"], label="Combined Error")
    plt.xlabel("Epoch")
    plt.ylabel("Error")
    plt.title("MLP: Validation Metrics per Epoch (lr=0.001)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/mlp_metrics_vs_epoch.png")
    plt.close()

    return model

def save_trajectory_plots(Xtr_raw, ytr, Xtr_fe):
    """Save trajectory visualizations for all 5 models (Section 3.4 Deliverable 1).

    visualizer.py is unmodified per project constraints. The Agg backend (set
    at module top) makes plt.show() a no-op, so the figure persists after
    plot_linear_trajectory() returns and we save it here.
    """
    configs = [
        ("analytic_raw", AnalyticalLinearRegression(),          Xtr_raw, ytr, False),
        ("sgd_raw",      SGDLinearRegression(learning_rate=0.01), Xtr_raw, ytr, False),
        ("analytic_fe",  AnalyticalLinearRegression(),          Xtr_fe,  ytr, True),
        ("sgd_fe",       SGDLinearRegression(learning_rate=0.01), Xtr_fe,  ytr, True),
    ]

    for name, model, Xtr, y, use_fe in configs:
        print(f"  Trajectory: {name}")
        model.fit(Xtr, y)
        plot_linear_trajectory(model, use_engineered_features=use_fe)
        plt.savefig(f"plots/traj_{name}.png", bbox_inches="tight")
        plt.close("all")

    # MLP
    print("  Trajectory: mlp")
    mlp = MLP(input_size=Xtr_raw.shape[1])
    mlp.fit(Xtr_raw, ytr, epochs=50, batch_size=32, lr=0.001)
    plot_linear_trajectory(mlp)
    plt.savefig("plots/traj_mlp.png", bbox_inches="tight")
    plt.close("all")

def main():
    os.makedirs("plots", exist_ok=True)

    Xtr_raw, Xte_raw, ytr, yte = prepare_dataset("data/ur10_dataset.csv")
    Xtr_raw, Xte_raw, ytr, yte = map(to_numpy, [Xtr_raw, Xte_raw, ytr, yte])

    # 1. Linear Regression (Raw Features) — Section 3.1
    print("Running Raw Feature Experiments...")
    raw_a = run_curve(Xtr_raw, ytr, Xte_raw, yte, "analytic")
    save_all_metric_plots("raw", "analytic", raw_a)
    raw_s = run_curve(Xtr_raw, ytr, Xte_raw, yte, "sgd")
    save_all_metric_plots("raw", "sgd", raw_s)

    # 2. Feature Engineering — Section 3.2
    print("Running Engineered Feature Experiments...")
    Xtr_fe = engineer_features(Xtr_raw)
    Xte_fe = engineer_features(Xte_raw)
    fe_a = run_curve(Xtr_fe, ytr, Xte_fe, yte, "analytic")
    save_all_metric_plots("fe", "analytic", fe_a)
    fe_s = run_curve(Xtr_fe, ytr, Xte_fe, yte, "sgd")
    save_all_metric_plots("fe", "sgd", fe_s)

    # 3. Neural Network — Section 3.3
    print("Running MLP Experiments...")
    plot_hyperparameter_tuning(Xtr_raw, ytr)          # Deliverable 1: LR sweep
    mlp_res = run_curve(Xtr_raw, ytr, Xte_raw, yte, "mlp")
    save_all_metric_plots("raw", "mlp", mlp_res)

    print("Running MLP epoch tracking...")
    run_mlp_epoch_tracking(Xtr_raw, ytr)              # Deliverables 2 & 3

    # 4. Final Comparison Table
    final_models = [("Analytic Raw", raw_a), ("SGD Raw", raw_s),
                    ("Analytic FE", fe_a),   ("SGD FE", fe_s),
                    ("MLP Neural",  mlp_res)]

    print("\nFinal TEST metrics @ largest N (80,000):")
    for name, out in final_models:
        print(f"{name:15s} | MSE {out['mse'][1][-1]:.4f} | Pos {out['pos'][1][-1]:.4f} | "
              f"Rot {out['rot'][1][-1]:.4f} | Comb {out['comb'][1][-1]:.4f}")

    # 5. Trajectory plots for all 5 models — Section 3.4
    print("\nGenerating trajectory plots for all 5 models...")
    save_trajectory_plots(Xtr_raw, ytr, Xtr_fe)
    print("All plots saved to plots/")

if __name__ == "__main__":
    main()
