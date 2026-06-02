import flwr as fl
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from collections import OrderedDict
from typing import List, Dict
import warnings
warnings.filterwarnings("ignore")

# ==================================================
# CONFIG
# ==================================================

PRETRAINED_PATH = "pretrained_mlp.pth"
SCALER_PATH     = "scaler_params.npz"
CLIENT1_PATH    = "client1.csv"
CLIENT2_PATH    = "client2.csv"
EVAL_PATH       = "eval.csv"

NUM_ROUNDS        = 20
LOCAL_EPOCHS_LIST = [1, 5, 10, 20]
BATCH_SIZE        = 512
LEARNING_RATE     = 0.001

FEATURE_COLS = [
    "u_q", "coolant", "u_d", "motor_speed",
    "i_d", "i_q", "ambient", "torque"
]
TARGET_COLS = [
    "pm", "stator_yoke", "stator_tooth", "stator_winding"
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if device.type == "cuda":
    print(f"  GPU: {torch.cuda.get_device_name(0)}\n")

# ==================================================
# MODEL
# ==================================================

class MotorTempMLP(nn.Module):
    def __init__(self, in_features=8, out_features=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(128, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, out_features),
        )

    def forward(self, x):
        return self.net(x)


def get_weights(model):
    return [val.cpu().numpy() for _, val in model.state_dict().items()]


def set_weights(model, weights):
    params_dict = zip(model.state_dict().keys(), weights)
    state_dict  = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    model.load_state_dict(state_dict, strict=True)

# ==================================================
# DATA LOADING
# ==================================================

def load_dataset(csv_path: str) -> TensorDataset:
    scaler_data = np.load(SCALER_PATH)
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    scaler_X.mean_  = scaler_data["X_mean"]
    scaler_X.scale_ = scaler_data["X_scale"]
    scaler_y.mean_  = scaler_data["y_mean"]
    scaler_y.scale_ = scaler_data["y_scale"]

    df = pd.read_csv(csv_path)
    X  = df[FEATURE_COLS].values.astype(np.float32)
    y  = df[TARGET_COLS].values.astype(np.float32)

    X = scaler_X.transform(X)
    y = scaler_y.transform(y)

    return TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32)
    )

# ==================================================
# EVALUATE ON ANY DATASET
# ==================================================

def evaluate_model(weights: List[np.ndarray], dataset: TensorDataset) -> float:
    model   = MotorTempMLP().to(device)
    loss_fn = nn.MSELoss()
    set_weights(model, weights)
    model.eval()

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        pin_memory=(device.type == "cuda")
    )

    total_loss = 0.0
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            total_loss += loss_fn(
                model(X_batch), y_batch
            ).item() * len(X_batch)

    return total_loss / len(dataset)

# ==================================================
# LOAD PRETRAINED WEIGHTS
# ==================================================

def load_pretrained_weights() -> List[np.ndarray]:
    model      = MotorTempMLP()
    checkpoint = torch.load(PRETRAINED_PATH, map_location="cpu")
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    print(f"  Pretrained weights loaded from {PRETRAINED_PATH}")
    return get_weights(model)

# ==================================================
# FLOWER CLIENT
# ==================================================

class MotorClient(fl.client.NumPyClient):
    def __init__(self, dataset: TensorDataset, local_epochs: int):
        self.dataset      = dataset
        self.local_epochs = local_epochs
        self.model        = MotorTempMLP().to(device)
        self.loss_fn      = nn.MSELoss()
        self.optimizer    = torch.optim.Adam(
            self.model.parameters(), lr=LEARNING_RATE
        )

    def get_parameters(self, config):
        return get_weights(self.model)

    def fit(self, parameters, config):
        set_weights(self.model, parameters)
        loader = DataLoader(
            self.dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            pin_memory=(device.type == "cuda")
        )
        self.model.train()
        for _ in range(self.local_epochs):
            for X_batch, y_batch in loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                self.optimizer.zero_grad()
                loss = self.loss_fn(self.model(X_batch), y_batch)
                loss.backward()
                self.optimizer.step()
        return get_weights(self.model), len(self.dataset), {}

    def evaluate(self, parameters, config):
        set_weights(self.model, parameters)
        loader = DataLoader(
            self.dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            pin_memory=(device.type == "cuda")
        )
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                total_loss += self.loss_fn(
                    self.model(X_batch), y_batch
                ).item() * len(X_batch)
        avg_loss = total_loss / len(self.dataset)
        return avg_loss, len(self.dataset), {"loss": avg_loss}

# ==================================================
# RUN ONE FL EXPERIMENT
# Returns (round_val_losses, final_global_weights)
# ==================================================

def run_experiment(local_epochs: int):
    print(f"\n{'='*55}")
    print(f"  Experiment: {local_epochs} local epoch(s) per round")
    print(f"{'='*55}")

    initial_weights   = load_pretrained_weights()
    round_losses      = []
    final_weights_ref = [None]   # mutable container to capture final weights

    class TrackingStrategy(fl.server.strategy.FedAvg):
        def aggregate_fit(self, server_round, results, failures):
            aggregated = super().aggregate_fit(server_round, results, failures)
            # Capture the aggregated weights after the final round
            if aggregated is not None and server_round == NUM_ROUNDS:
                params, _ = aggregated
                final_weights_ref[0] = fl.common.parameters_to_ndarrays(params)
            return aggregated

        def aggregate_evaluate(self, server_round, results, failures):
            agg = super().aggregate_evaluate(server_round, results, failures)
            if results:
                losses = [r.metrics["loss"] for _, r in results]
                avg    = float(np.mean(losses))
                round_losses.append(avg)
                print(f"  Round {server_round:>2}/{NUM_ROUNDS} | "
                      f"Val loss: {avg:.6f}")
            return agg

    strategy = TrackingStrategy(
        initial_parameters=fl.common.ndarrays_to_parameters(initial_weights),
        min_fit_clients=2,
        min_evaluate_clients=2,
        min_available_clients=2,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
    )

    ds1 = load_dataset(CLIENT1_PATH)
    ds2 = load_dataset(CLIENT2_PATH)

    def client_fn(cid: str):
        return MotorClient([ds1, ds2][int(cid)], local_epochs)

    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=2,
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0.5},
    )

    return round_losses, final_weights_ref[0]

# ==================================================
# LOAD EVAL DATASET ONCE
# ==================================================

print("Loading eval.csv...")
eval_dataset = load_dataset(EVAL_PATH)
print(f"  Eval samples: {len(eval_dataset):,}\n")

# ==================================================
# RUN ALL 4 EXPERIMENTS
# ==================================================

all_val_losses:  Dict[int, List[float]] = {}
all_eval_losses: Dict[int, float]       = {}

for epochs in LOCAL_EPOCHS_LIST:
    val_losses, final_weights = run_experiment(epochs)
    all_val_losses[epochs] = val_losses

    # Evaluate final global model on held-out eval.csv
    if final_weights is not None:
        eval_loss = evaluate_model(final_weights, eval_dataset)
    else:
        # Fallback: use pretrained weights if aggregation didn't capture
        eval_loss = evaluate_model(load_pretrained_weights(), eval_dataset)

    all_eval_losses[epochs] = eval_loss
    print(f"  → eval.csv test loss: {eval_loss:.6f}")

# ==================================================
# PLOT
# ==================================================

print("\n\nPlotting results...")

colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
styles = ["-", "--", "-.", ":"]

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# --- Left: Val loss per round ---
ax1 = axes[0]
for (epochs, losses), color, style in zip(
    all_val_losses.items(), colors, styles
):
    rounds = list(range(1, len(losses) + 1))
    ax1.plot(
        rounds, losses,
        label=f"{epochs} local epoch(s)",
        color=color,
        linestyle=style,
        linewidth=2,
        marker="o",
        markersize=4
    )
ax1.set_xlabel("Communication Round", fontsize=12)
ax1.set_ylabel("Avg Val Loss (normalized MSE)", fontsize=12)
ax1.set_title("Val Loss per Communication Round\n(client1 + client2)", fontsize=12)
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)

# --- Right: Final eval.csv test loss bar chart ---
ax2 = axes[1]
epoch_labels = [str(e) for e in LOCAL_EPOCHS_LIST]
eval_values  = [all_eval_losses[e] for e in LOCAL_EPOCHS_LIST]
bars = ax2.bar(
    epoch_labels, eval_values,
    color=colors, width=0.5, edgecolor="white"
)
# Annotate bars
for bar, val in zip(bars, eval_values):
    ax2.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.0002,
        f"{val:.5f}",
        ha="center", va="bottom", fontsize=10
    )
ax2.set_xlabel("Local Epochs per Round", fontsize=12)
ax2.set_ylabel("Test Loss on eval.csv (normalized MSE)", fontsize=12)
ax2.set_title("Final Global Model — Held-out Test Loss\n(eval.csv, never seen during training)", fontsize=12)
ax2.grid(True, alpha=0.3, axis="y")
ax2.set_ylim(min(eval_values) * 0.98, max(eval_values) * 1.02)

fig.suptitle(
    "Federated Learning — Local Epochs vs Communication Rounds\n"
    "Motor Temperature MLP | FedAvg | 2 Clients",
    fontsize=13, fontweight="bold"
)
plt.tight_layout()
plt.savefig("fl_comparison.png", dpi=150)
print("Plot saved → fl_comparison.png")
plt.show()

# ==================================================
# SUMMARY TABLE
# ==================================================

print("\n" + "="*62)
print(f"{'Local Epochs':>14} | {'Best Val Loss':>13} | "
      f"{'Best Round':>10} | {'Eval Loss':>10}")
print("="*62)
for epochs in LOCAL_EPOCHS_LIST:
    losses = all_val_losses[epochs]
    if losses:
        best_round = int(np.argmin(losses)) + 1
        print(
            f"{epochs:>14} | {min(losses):>13.6f} | "
            f"{best_round:>10} | {all_eval_losses[epochs]:>10.6f}"
        )
print("="*62)