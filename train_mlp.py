import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# ==================================================
# CONFIG
# ==================================================

DATA_PATH = "pretrain.csv"
SAVE_PATH     = "pretrained_mlp.pth"
SCALER_PATH   = "scaler_params.npz"
EPOCHS        = 50
BATCH_SIZE    = 2048
LEARNING_RATE = 0.001
VAL_SPLIT     = 0.1
PATIENCE      = 7

FEATURE_COLS = [
    "u_q", "coolant", "u_d", "motor_speed",
    "i_d", "i_q", "ambient", "torque"
]

TARGET_COLS = [
    "pm", "stator_yoke", "stator_tooth", "stator_winding"
]

# ==================================================
# DEVICE
# ==================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if device.type == "cuda":
    print(f"  GPU: {torch.cuda.get_device_name(0)}")

# ==================================================
# LOAD DATA
# ==================================================

print("\nLoading data...")
df = pd.read_csv(DATA_PATH)
print(f"  Rows   : {len(df):,}")
print(f"  Columns: {df.shape[1]}")

X = df[FEATURE_COLS].values.astype(np.float32)
y = df[TARGET_COLS].values.astype(np.float32)

# ==================================================
# TRAIN / VALIDATION SPLIT
# ==================================================

X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=VAL_SPLIT,
    random_state=42,
    shuffle=True
)

print(f"\n  Train samples : {len(X_train):,}")
print(f"  Val   samples : {len(X_val):,}")

# ==================================================
# NORMALIZATION
# Fit scalers on train only — never on val/test
# Both inputs AND outputs are normalized
# ==================================================

scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train = scaler_X.fit_transform(X_train)
X_val   = scaler_X.transform(X_val)

y_train = scaler_y.fit_transform(y_train)
y_val   = scaler_y.transform(y_val)

# Save scaler params so federated clients can use the same normalization
np.savez(
    SCALER_PATH,
    X_mean=scaler_X.mean_,   X_scale=scaler_X.scale_,
    y_mean=scaler_y.mean_,   y_scale=scaler_y.scale_
)
print(f"\nScaler saved  → {SCALER_PATH}")

# ==================================================
# DATALOADERS
# ==================================================

def make_loader(X, y, batch_size, shuffle):
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32)
    ds  = TensorDataset(X_t, y_t)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=(device.type == "cuda"),
        num_workers=0
    )

train_loader = make_loader(X_train, y_train, BATCH_SIZE, shuffle=True)
val_loader   = make_loader(X_val,   y_val,   BATCH_SIZE, shuffle=False)

# ==================================================
# MODEL
# Wider layers + BatchNorm + Dropout vs original
# Original: 8 -> 64 -> 64 -> 4
# Upgraded: 8 -> 128 -> 128 -> 64 -> 4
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


model = MotorTempMLP().to(device)
total_params = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {total_params:,}")

# ==================================================
# LOSS / OPTIMIZER / SCHEDULER
# ==================================================

loss_fn   = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# Halves LR after 3 epochs of no val improvement
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=3,
    verbose=True
)

# ==================================================
# TRAINING LOOP
# ==================================================

train_losses = []
val_losses   = []
best_val     = float("inf")
no_improve   = 0

print("\n" + "=" * 58)
print(f"{'Epoch':>6} | {'Train Loss':>12} | {'Val Loss':>12} | {'LR':>10}")
print("=" * 58)

for epoch in range(1, EPOCHS + 1):

    # ---------- TRAIN ----------
    model.train()
    running_loss = 0.0

    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        predictions = model(X_batch)
        loss = loss_fn(predictions, y_batch)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * len(X_batch)

    train_loss = running_loss / len(train_loader.dataset)

    # ---------- VALIDATE ----------
    model.eval()
    running_loss = 0.0

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            predictions = model(X_batch)
            running_loss += loss_fn(predictions, y_batch).item() * len(X_batch)

    val_loss = running_loss / len(val_loader.dataset)

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    # ---------- SCHEDULER ----------
    scheduler.step(val_loss)
    current_lr = optimizer.param_groups[0]["lr"]

    print(f"{epoch:>6} | {train_loss:>12.6f} | {val_loss:>12.6f} | {current_lr:>10.6f}")

    # ---------- CHECKPOINT ----------
    if val_loss < best_val:
        best_val   = val_loss
        no_improve = 0
        torch.save({
            "epoch":                epoch,
            "model_state_dict":     model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss":             best_val,
        }, SAVE_PATH)
    else:
        no_improve += 1
        if no_improve >= PATIENCE:
            print(f"\nEarly stopping triggered at epoch {epoch}")
            print(f"No val improvement for {PATIENCE} consecutive epochs.")
            break

print("=" * 58)
print(f"\nBest val loss : {best_val:.6f}")
print(f"Model saved   → {SAVE_PATH}")

# ==================================================
# LOSS CURVE
# ==================================================

plt.figure(figsize=(9, 4))
plt.plot(train_losses, label="Train Loss", linewidth=1.5)
plt.plot(val_losses,   label="Val Loss",   linewidth=1.5)
plt.xlabel("Epoch")
plt.ylabel("MSE Loss (normalized scale)")
plt.title("Motor Temperature MLP — Training Curve")
plt.legend()
plt.tight_layout()
plt.savefig("training_curve.png", dpi=150)
print(f"Loss curve    → training_curve.png")
plt.show()