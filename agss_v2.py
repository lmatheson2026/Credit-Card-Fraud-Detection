import os
import copy
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve, auc, classification_report
from sklearn.cluster import DBSCAN
from imblearn.over_sampling import SMOTE

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# --- Device Configuration ---
print("Checking for CUDA/GPU availability...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Executing on: {device}")

if device.type == 'cuda':
    print(f"Found Device: {torch.cuda.get_device_name(0)}")

print("\nLoading dataset...")
df = pd.read_csv('./data/creditcard.csv')

X = df.drop('Class', axis=1)
y = df['Class']

# --- Three-Way Split (64% Train / 16% Val / 20% Test) ---
# V2 FIX: Separate val set so threshold selection never touches the test set.
print("Splitting data into Train / Val / Test folds...")
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.2, random_state=42, stratify=y_train_val
)
print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

# --- Data Preprocessing ---
# Scaler is fit ONLY on train to prevent leakage into val or test.
print("Standardizing 'Time' and 'Amount' features...")
scaler = StandardScaler()
cols_to_scale = ['Time', 'Amount']

X_train_scaled = X_train.copy()
X_val_scaled = X_val.copy()
X_test_scaled = X_test.copy()

X_train_scaled[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
X_val_scaled[cols_to_scale] = scaler.transform(X_val[cols_to_scale])
X_test_scaled[cols_to_scale] = scaler.transform(X_test[cols_to_scale])

# --- Custom Oversampling with DBSCAN-SMOTE (AGSS) ---
def apply_dbscan_smote(X, y, eps=10.0, min_samples=3):
    """
    Isolates dense minority clusters via DBSCAN, removes overlapping noise
    points, then applies SMOTE only to the clean safe core.
    """
    print("\n--- Initiating DBSCAN-SMOTE Pipeline ---")

    X_minority = X[y == 1]
    X_majority = X[y == 0]

    print(f"Original Fraud points: {len(X_minority)}")
    print(f"Running DBSCAN clustering (eps={eps}, min_samples={min_samples})...")

    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    clusters = dbscan.fit_predict(X_minority)

    safe_mask = clusters != -1
    X_minority_safe = X_minority[safe_mask]
    noise_count = len(X_minority) - len(X_minority_safe)

    print(f"DBSCAN removed {noise_count} overlapping noise points.")
    print(f"Safe Fraud core points retained: {len(X_minority_safe)}")

    X_filtered = pd.concat([X_majority, X_minority_safe])
    y_filtered = pd.Series([0] * len(X_majority) + [1] * len(X_minority_safe))

    print("Applying SMOTE inside safe boundaries...")
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_filtered, y_filtered)

    return X_resampled, y_resampled

# AGSS is applied only to the training fold
X_train_agss, y_train_agss = apply_dbscan_smote(X_train_scaled, y_train, eps=10.0, min_samples=3)
print(f"Post-AGSS training set: {sum(y_train_agss)} fraud / {len(y_train_agss)} total")

print("\nConverting data to PyTorch Tensors...")
X_train_tensor = torch.FloatTensor(X_train_agss.values)
y_train_tensor = torch.FloatTensor(y_train_agss.values).unsqueeze(1)
X_val_tensor   = torch.FloatTensor(X_val_scaled.values)
y_val_tensor   = torch.FloatTensor(y_val.values).unsqueeze(1)
X_test_tensor  = torch.FloatTensor(X_test_scaled.values)
y_test_tensor  = torch.FloatTensor(y_test.values).unsqueeze(1)

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

# --- Model Architecture ---
# V2 FIX: Outputs raw logits. BCEWithLogitsLoss fuses sigmoid + BCE in one
# numerically stable operation; sigmoid is only applied at inference time.
print("Building the Deep Learning Model...")

class FraudMLP(nn.Module):
    def __init__(self, input_dim):
        super(FraudMLP, self).__init__()
        self.layer1 = nn.Linear(input_dim, 64)
        self.bn1    = nn.BatchNorm1d(64)

        self.layer2 = nn.Linear(64, 32)
        self.bn2    = nn.BatchNorm1d(32)

        self.layer3 = nn.Linear(32, 16)
        self.bn3    = nn.BatchNorm1d(16)

        self.output_layer = nn.Linear(16, 1)
        self.relu    = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = self.dropout(self.relu(self.bn1(self.layer1(x))))
        x = self.dropout(self.relu(self.bn2(self.layer2(x))))
        x = self.dropout(self.relu(self.bn3(self.layer3(x))))
        return self.output_layer(x)  # Raw logits — no sigmoid here

input_dim = X_train_tensor.shape[1]
model = FraudMLP(input_dim).to(device)

# BCEWithLogitsLoss is numerically more stable than BCELoss + manual sigmoid
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
# V2 FIX: Reduce LR when val AUPRC stops improving
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='max', patience=3, factor=0.5
)

# --- Training Loop with Early Stopping ---
print("\nInitiating training...")
EPOCHS   = 50
PATIENCE = 7  # stop if val AUPRC doesn't improve for 7 consecutive epochs

train_losses, val_losses   = [], []
train_auprcs, val_auprcs   = [], []
best_val_auprc  = 0.0
best_model_state = None
no_improve_count = 0
epochs_run = 0

for epoch in range(EPOCHS):
    model.train()
    epoch_train_loss = 0
    train_preds, train_targets = [], []

    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)

        optimizer.zero_grad()
        logits = model(batch_X)
        loss = criterion(logits, batch_y)
        loss.backward()
        optimizer.step()

        epoch_train_loss += loss.item() * batch_X.size(0)
        # Apply sigmoid to logits for AUPRC calculation
        train_preds.extend(torch.sigmoid(logits).detach().cpu().numpy())
        train_targets.extend(batch_y.cpu().numpy())

    epoch_train_loss /= len(train_loader.dataset)
    train_losses.append(epoch_train_loss)

    precision_t, recall_t, _ = precision_recall_curve(train_targets, train_preds)
    train_auprc = auc(recall_t, precision_t)
    train_auprcs.append(train_auprc)

    # --- Validation on Val Set (never touches test) ---
    model.eval()
    with torch.no_grad():
        val_logits = model(X_val_tensor.to(device))
        val_loss   = criterion(val_logits, y_val_tensor.to(device)).item()
        val_losses.append(val_loss)

        val_probs   = torch.sigmoid(val_logits).cpu().numpy()
        val_targets = y_val.values

        precision_v, recall_v, _ = precision_recall_curve(val_targets, val_probs)
        val_auprc = auc(recall_v, precision_v)
        val_auprcs.append(val_auprc)

    epochs_run += 1
    print(f"Epoch {epoch+1:02d}/{EPOCHS} | loss: {epoch_train_loss:.4f} | auprc: {train_auprc:.4f} | val_loss: {val_loss:.4f} | val_auprc: {val_auprc:.4f}")

    scheduler.step(val_auprc)

    if val_auprc > best_val_auprc:
        best_val_auprc = val_auprc
        best_model_state = copy.deepcopy(model.state_dict())
        no_improve_count = 0
    else:
        no_improve_count += 1
        if no_improve_count >= PATIENCE:
            print(f"\nEarly stopping triggered at epoch {epoch+1} (no improvement for {PATIENCE} epochs).")
            break

# --- Load Best Checkpoint ---
print("\n--- LOADING BEST MODEL WEIGHTS ---")
model.load_state_dict(best_model_state)
print(f"Restored weights from best val epoch (Val AUPRC: {best_val_auprc:.4f})")

# Save to disk so the result is reproducible without retraining
os.makedirs('./checkpoints', exist_ok=True)
torch.save(best_model_state, './checkpoints/agss_v2_best.pt')
print("Checkpoint saved to './checkpoints/agss_v2_best.pt'")

# --- V2 FIX: Select Threshold on Val Set ---
# The threshold is chosen here, on data the test set has never seen.
model.eval()
with torch.no_grad():
    val_logits = model(X_val_tensor.to(device))
    val_probs  = torch.sigmoid(val_logits).cpu().numpy()

precision_v, recall_v, thresholds_v = precision_recall_curve(y_val.values, val_probs)
fscore_v = (2 * precision_v * recall_v) / (precision_v + recall_v + 1e-8)
ix_v = np.argmax(fscore_v)
optimal_threshold = thresholds_v[ix_v] if ix_v < len(thresholds_v) else 0.5
print(f"\nOptimal F1 threshold (from val set): {optimal_threshold:.4f}")

# --- Final Evaluation on Test Set (used exactly once) ---
print("\n--- FINAL EVALUATION (Test Set) ---")
model.eval()
with torch.no_grad():
    test_logits = model(X_test_tensor.to(device))
    test_probs  = torch.sigmoid(test_logits).cpu().numpy()

precision_f, recall_f, _ = precision_recall_curve(y_test, test_probs)
pr_auc = auc(recall_f, precision_f)
print(f"\nFinal Test AUPRC: {pr_auc:.4f}")

print("\n--- Classification Report (Default 50% Threshold) ---")
y_pred_50 = (test_probs > 0.5).astype(int)
print(classification_report(y_test, y_pred_50))

print(f"\n--- Classification Report (Val-Selected F1 Threshold: {optimal_threshold:.4f}) ---")
y_pred_opt = (test_probs > optimal_threshold).astype(int)
print(classification_report(y_test, y_pred_opt))

# --- Graphs ---
print("\nGenerating training graphs...")
epochs_range = range(1, epochs_run + 1)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('v2 — AGSS with Clean Evaluation', fontsize=14, fontweight='bold')

ax1.plot(epochs_range, train_auprcs, 'b', linewidth=2, label='Training AUPRC')
ax1.plot(epochs_range, val_auprcs,   'r', linewidth=2, label='Validation AUPRC')
ax1.set_title('AUPRC per Epoch')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('AUPRC')
ax1.set_ylim(0.0, 1.05)
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)

ax2.plot(epochs_range, train_losses, 'b', linewidth=2, label='Training Loss')
ax2.plot(epochs_range, val_losses,   'r', linewidth=2, label='Validation Loss')
ax2.set_title('Loss per Epoch')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
os.makedirs('./graphs', exist_ok=True)
plt.savefig('./graphs/agss_v2_metrics.png', dpi=300, bbox_inches='tight')
print("SUCCESS: Graphs saved to './graphs/agss_v2_metrics.png'")
print("SUCCESS: Graphs saved to './graphs/agss_metrics.png'")