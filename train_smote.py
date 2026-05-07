import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve, auc, classification_report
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

# Fit ONLY on training data to prevent data leakage
X_train_scaled[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
X_test_scaled[cols_to_scale] = scaler.transform(X_test[cols_to_scale])

# --- Oversampling with SMOTE ---
print(f"\nOriginal training fraud rate: {sum(y_train)} / {len(y_train)}")
print("Applying SMOTE to training fold...")

smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

print(f"Post-SMOTE training fraud rate: {sum(y_train_smote)} / {len(y_train_smote)}")


print("\nConverting data to PyTorch Tensors...")
# Convert Pandas DataFrames/Series to PyTorch FloatTensors
X_train_tensor = torch.FloatTensor(X_train_smote.values)
y_train_tensor = torch.FloatTensor(y_train_smote.values).unsqueeze(1) # Add dimension for BCE Loss
X_test_tensor = torch.FloatTensor(X_test_scaled.values)
y_test_tensor = torch.FloatTensor(y_test.values).unsqueeze(1)

# Create DataLoader for batching during training
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

# --- Model Architecture ---
print("Building the Deep Learning Model...")

class FraudMLP(nn.Module):
    def __init__(self, input_dim):
        super(FraudMLP, self).__init__()
        self.layer1 = nn.Linear(input_dim, 64)
        self.layer2 = nn.Linear(64, 32)
        self.layer3 = nn.Linear(32, 16)
        self.output_layer = nn.Linear(16, 1)
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.dropout(self.relu(self.layer1(x)))
        x = self.dropout(self.relu(self.layer2(x)))
        x = self.dropout(self.relu(self.layer3(x)))
        x = self.sigmoid(self.output_layer(x))
        return x

input_dim = X_train_tensor.shape[1]
model = FraudMLP(input_dim).to(device)

# Loss and Optimizer
criterion = nn.BCELoss() # Binary Cross Entropy Loss for probabilities
optimizer = optim.Adam(model.parameters(), lr=0.001)

# --- Training Loop ---
print("\nInitiating training...")
epochs = 15

# Lists to hold metrics for graphing
train_losses, val_losses = [], []
train_auprcs, val_auprcs = [], []

for epoch in range(epochs):
    model.train()
    epoch_train_loss = 0
    train_preds = []
    train_targets = []

    # Iterate through batches
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)

        # Forward pass
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        
        # Backward pass and optimize
        loss.backward()
        optimizer.step()

        epoch_train_loss += loss.item() * batch_X.size(0)
        
        # Store predictions for calculating train AUPRC
        train_preds.extend(outputs.detach().cpu().numpy())
        train_targets.extend(batch_y.cpu().numpy())

    # Calculate Epoch Training Metrics
    epoch_train_loss /= len(train_loader.dataset)
    train_losses.append(epoch_train_loss)
    
    precision, recall, _ = precision_recall_curve(train_targets, train_preds)
    train_auprc = auc(recall, precision)
    train_auprcs.append(train_auprc)

    # Validation Phase
    model.eval()
    with torch.no_grad():
        val_X = X_test_tensor.to(device)
        val_y = y_test_tensor.to(device)
        
        val_outputs = model(val_X)
        val_loss = criterion(val_outputs, val_y).item()
        val_losses.append(val_loss)

        val_preds = val_outputs.cpu().numpy()
        val_targets = val_y.cpu().numpy()
        
        precision_v, recall_v, _ = precision_recall_curve(val_targets, val_preds)
        val_auprc = auc(recall_v, precision_v)
        val_auprcs.append(val_auprc)

    print(f"Epoch {epoch+1}/{epochs} - loss: {epoch_train_loss:.4f} - auprc: {train_auprc:.4f} - val_loss: {val_loss:.4f} - val_auprc: {val_auprc:.4f}")

# --- Evaluation on Test Set ---
print("\n--- FINAL EVALUATION ---")
model.eval()
with torch.no_grad():
    y_pred_prob = model(X_test_tensor.to(device)).cpu().numpy()
    
y_pred_binary = (y_pred_prob > 0.5).astype(int)

# Calculate exact Area Under the Precision-Recall Curve
precision, recall, _ = precision_recall_curve(y_test, y_pred_prob)
pr_auc = auc(recall, precision)

print(f"\nFinal Test AUPRC: {pr_auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_binary))

# Generate and save Training Graphs
print("\nGenerating training graphs...")

epochs_range = range(1, epochs + 1)

plt.figure(figsize=(14, 6))

# Plot AUPRC
plt.subplot(1, 2, 1)
plt.plot(epochs_range, train_auprcs, 'b', label='Training AUPRC (SMOTE)')
plt.plot(epochs_range, val_auprcs, 'r', label='Validation AUPRC (Imbalanced)')
plt.title('Training vs Validation AUPRC')
plt.xlabel('Epochs')
plt.ylabel('AUPRC')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot Loss
plt.subplot(1, 2, 2)
plt.plot(epochs_range, train_losses, 'b', label='Training Loss')
plt.plot(epochs_range, val_losses, 'r', label='Validation Loss')
plt.title('Training vs Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('./graphs/smote_metrics.png', dpi=300)
print("SUCCESS: Graphs saved to './graphs/smote_metrics.png'")