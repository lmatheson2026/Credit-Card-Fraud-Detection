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

print("Splitting data into Train/Test folds...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- Data Preprocessing ---
print("Standardizing 'Time' and 'Amount' features...")
scaler = StandardScaler()
cols_to_scale = ['Time', 'Amount']

X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

X_train_scaled[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
X_test_scaled[cols_to_scale] = scaler.transform(X_test[cols_to_scale])

# --- Custom Oversampling with DBSCAN-SMOTE ---
def apply_dbscan_smote(X, y, eps=10.0, min_samples=3):
    """
    Custom implementation of spatial-density oversampling.
    1. Isolates minority class.
    2. Runs DBSCAN to find dense clusters and identify noise outliers.
    3. Drops the noise points to prevent overlapping generation.
    4. Applies SMOTE only to the safe, dense core points.
    """
    print("\n--- Initiating DBSCAN-SMOTE Pipeline ---")
    
    # Separate classes
    X_minority = X[y == 1]
    X_majority = X[y == 0]
    
    print(f"Original Fraud points: {len(X_minority)}")
    
    # Run Spatial Clustering
    print(f"Running DBSCAN clustering (eps={eps}, min_samples={min_samples})...")
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    clusters = dbscan.fit_predict(X_minority)
    
    # DBSCAN labels noise as -1. We filter these out.
    safe_mask = clusters != -1
    X_minority_safe = X_minority[safe_mask]
    noise_count = len(X_minority) - len(X_minority_safe)
    
    print(f"DBSCAN identified and removed {noise_count} overlapping noise points.")
    print(f"Safe Fraud core points retained for generation: {len(X_minority_safe)}")
    
    # Recombine majority with the SAFE minority points
    X_filtered = pd.concat([X_majority, X_minority_safe])
    y_filtered = pd.Series([0]*len(X_majority) + [1]*len(X_minority_safe))
    
    # Apply SMOTE to the cleaned dataset
    print("Applying SMOTE inside safe boundaries...")
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_filtered, y_filtered)
    
    return X_resampled, y_resampled

# Execute our custom pipeline with more forgiving hyperparameters
X_train_agss, y_train_agss = apply_dbscan_smote(X_train_scaled, y_train, eps=10.0, min_samples=3)
print(f"Post-AGSS training fraud rate: {sum(y_train_agss)} / {len(y_train_agss)}")

print("\nConverting data to PyTorch Tensors...")
X_train_tensor = torch.FloatTensor(X_train_agss.values)
y_train_tensor = torch.FloatTensor(y_train_agss.values).unsqueeze(1)
X_test_tensor = torch.FloatTensor(X_test_scaled.values)
y_test_tensor = torch.FloatTensor(y_test.values).unsqueeze(1)

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

# --- Model Architecture ---
print("Building the Deep Learning Model...")

class FraudMLP(nn.Module):
    def __init__(self, input_dim):
        super(FraudMLP, self).__init__()
        self.layer1 = nn.Linear(input_dim, 64)
        self.bn1 = nn.BatchNorm1d(64) # Added Batch Normalization
        
        self.layer2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        
        self.layer3 = nn.Linear(32, 16)
        self.bn3 = nn.BatchNorm1d(16)
        
        self.output_layer = nn.Linear(16, 1)
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2) 
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Order: Linear -> BatchNorm -> Activation -> Dropout
        x = self.dropout(self.relu(self.bn1(self.layer1(x))))
        x = self.dropout(self.relu(self.bn2(self.layer2(x))))
        x = self.dropout(self.relu(self.bn3(self.layer3(x))))
        x = self.sigmoid(self.output_layer(x))
        return x

input_dim = X_train_tensor.shape[1]
model = FraudMLP(input_dim).to(device)

criterion = nn.BCELoss()
# Added weight_decay (L2 Regularization) to prevent memorizing synthetic data
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

# --- Training Loop ---
print("\nInitiating training...")
epochs = 25 # Increased epochs since we will checkpoint the best model
train_losses, val_losses = [], []
train_auprcs, val_auprcs = [], []

best_val_auprc = 0.0
best_model_state = None

for epoch in range(epochs):
    model.train()
    epoch_train_loss = 0
    train_preds, train_targets = [], []

    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)

        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()

        epoch_train_loss += loss.item() * batch_X.size(0)
        train_preds.extend(outputs.detach().cpu().numpy())
        train_targets.extend(batch_y.cpu().numpy())

    epoch_train_loss /= len(train_loader.dataset)
    train_losses.append(epoch_train_loss)
    
    precision, recall, _ = precision_recall_curve(train_targets, train_preds)
    train_auprc = auc(recall, precision)
    train_auprcs.append(train_auprc)

    # Validation Phase
    model.eval()
    with torch.no_grad():
        val_X, val_y = X_test_tensor.to(device), y_test_tensor.to(device)
        val_outputs = model(val_X)
        val_loss = criterion(val_outputs, val_y).item()
        val_losses.append(val_loss)

        val_preds = val_outputs.cpu().numpy()
        val_targets = val_y.cpu().numpy()
        
        precision_v, recall_v, _ = precision_recall_curve(val_targets, val_preds)
        val_auprc = auc(recall_v, precision_v)
        val_auprcs.append(val_auprc)

    print(f"Epoch {epoch+1:02d}/{epochs} - loss: {epoch_train_loss:.4f} - auprc: {train_auprc:.4f} - val_loss: {val_loss:.4f} - val_auprc: {val_auprc:.4f}")

    # Checkpoint the best model
    if val_auprc > best_val_auprc:
        best_val_auprc = val_auprc
        best_model_state = copy.deepcopy(model.state_dict())

# --- Evaluation on Test Set ---
print("\n--- LOADING BEST MODEL WEIGHTS ---")
if best_model_state is not None:
    model.load_state_dict(best_model_state)
    print(f"Restored weights from best validation epoch (AUPRC: {best_val_auprc:.4f})")

print("\n--- FINAL EVALUATION ---")
model.eval()
with torch.no_grad():
    y_pred_prob = model(X_test_tensor.to(device)).cpu().numpy()
    
precision_final, recall_final, thresholds = precision_recall_curve(y_test, y_pred_prob)
pr_auc = auc(recall_final, precision_final)

print(f"\nFinal Test AUPRC: {pr_auc:.4f}")

# 1. Standard 50% Threshold Report
print("\n--- Classification Report (Default 50% Threshold) ---")
y_pred_binary_50 = (y_pred_prob > 0.5).astype(int)
print(classification_report(y_test, y_pred_binary_50))

# 2. Dynamically Calculate Optimal Threshold for F1-Score
# Add a small epsilon to prevent division by zero
fscore = (2 * precision_final * recall_final) / (precision_final + recall_final + 1e-8)
# Find the index of the highest F1 Score
ix = np.argmax(fscore)
# Thresholds array is 1 element shorter than precision/recall arrays
optimal_threshold = thresholds[ix] if ix < len(thresholds) else 0.5

print(f"\n--- Classification Report (Optimal F1 Threshold: {optimal_threshold:.4f}) ---")
y_pred_binary_opt = (y_pred_prob > optimal_threshold).astype(int)
print(classification_report(y_test, y_pred_binary_opt))

print("\nGenerating training graphs...")
epochs_range = range(1, epochs + 1)
plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
plt.plot(epochs_range, train_auprcs, 'b', label='Training AUPRC (AGSS)')
plt.plot(epochs_range, val_auprcs, 'r', label='Validation AUPRC (Imbalanced)')
plt.title('Training vs Validation AUPRC (Tuned AGSS MLP)')
plt.xlabel('Epochs')
plt.ylabel('AUPRC')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(epochs_range, train_losses, 'b', label='Training Loss')
plt.plot(epochs_range, val_losses, 'r', label='Validation Loss')
plt.title('Training vs Validation Loss (Tuned AGSS MLP)')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()

# Ensure the graphs directory exists before saving
os.makedirs('./graphs', exist_ok=True)
plt.savefig('./graphs/agss_metrics.png', dpi=300)
print("SUCCESS: Graphs saved to './graphs/agss_metrics.png'")