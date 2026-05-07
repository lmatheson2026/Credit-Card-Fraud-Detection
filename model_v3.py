import os
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_recall_curve, auc, classification_report, confusion_matrix
)

import warnings
warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
os.environ['PYTHONHASHSEED'] = str(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class Autoencoder(nn.Module):
    def __init__(self, input_size, encoding_size):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, encoding_size),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(encoding_size, 64),
            nn.ReLU(),
            nn.Linear(64, input_size),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


class Classifier(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.fc = nn.Linear(input_size, 1)

    def forward(self, x):
        return self.fc(x)


class HybridModel(nn.Module):
    def __init__(self, autoencoder, classifier):
        super().__init__()
        self.autoencoder = autoencoder
        self.classifier  = classifier

    def forward(self, x):
        return self.classifier(self.autoencoder.encoder(x))


def main():
    print(f"Using device: {device}")

    df = pd.read_csv('./data/creditcard.csv')
    print(f"Dataset: {df.shape} | Fraud rate: {df['Class'].mean()*100:.3f}%")

    X = df.drop('Class', axis=1).values
    y = df['Class'].values

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.2, random_state=SEED, stratify=y_train_val
    )
    print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    X_train_t, X_val_t, X_test_t = [torch.tensor(a, dtype=torch.float32) for a in (X_train, X_val, X_test)]
    y_train_t, y_val_t = [torch.tensor(a, dtype=torch.float32) for a in (y_train, y_val)]

    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t), batch_size=64, shuffle=True
    )

    encoding_size = 32
    autoencoder   = Autoencoder(X_train.shape[1], encoding_size)
    classifier    = Classifier(encoding_size)
    model         = HybridModel(autoencoder, classifier).to(device)
    print(model)

    clf_criterion   = nn.BCEWithLogitsLoss()
    recon_criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5)

    EPOCHS       = 50
    PATIENCE     = 7
    RECON_WEIGHT = 0.1

    train_losses, val_losses = [], []
    train_auprcs, val_auprcs = [], []
    best_val_auprc   = 0.0
    best_model_state = None
    no_improve       = 0

    print("\nTraining")
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0
        train_preds, train_targets = [], []

        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()

            logits     = model(batch_X)
            clf_loss   = clf_criterion(logits, batch_y.unsqueeze(1))
            recon_loss = recon_criterion(model.autoencoder(batch_X), batch_X)
            loss = clf_loss + RECON_WEIGHT * recon_loss

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * batch_X.size(0)
            train_preds.extend(torch.sigmoid(logits).detach().cpu().numpy())
            train_targets.extend(batch_y.cpu().numpy())

        epoch_loss /= len(train_loader.dataset)
        train_losses.append(epoch_loss)

        p, r, _ = precision_recall_curve(train_targets, train_preds)
        train_auprcs.append(auc(r, p))

        model.eval()
        with torch.no_grad():
            X_val_d    = X_val_t.to(device)
            val_logits = model(X_val_d)
            val_loss   = (
                clf_criterion(val_logits, y_val_t.unsqueeze(1).to(device)).item()
                + RECON_WEIGHT * recon_criterion(model.autoencoder(X_val_d), X_val_d).item()
            )
            val_probs = torch.sigmoid(val_logits).cpu().numpy()

        val_losses.append(val_loss)
        p, r, _ = precision_recall_curve(y_val, val_probs)
        val_auprc = auc(r, p)
        val_auprcs.append(val_auprc)

        print(f"Epoch {epoch+1:02d}/{EPOCHS} | loss: {epoch_loss:.4f} | auprc: {train_auprcs[-1]:.4f} | val_loss: {val_loss:.4f} | val_auprc: {val_auprc:.4f}")
        scheduler.step(val_auprc)

        if val_auprc > best_val_auprc:
            best_val_auprc   = val_auprc
            best_model_state = copy.deepcopy(model.state_dict())
            no_improve       = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"Early stopping at epoch {epoch+1}.")
                break

    model.load_state_dict(best_model_state)
    print(f"\nBest val AUPRC: {best_val_auprc:.4f}")

    os.makedirs('./checkpoints', exist_ok=True)
    torch.save(best_model_state, './checkpoints/model_v3_best.pt')
    print("Checkpoint saved to ./checkpoints/model_v3_best.pt")

    # Tune classification threshold on val set
    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(X_val_t.to(device))).cpu().numpy()

    p, r, thresholds = precision_recall_curve(y_val, val_probs)
    fscore = (2 * p * r) / (p + r + 1e-8)
    ix = np.argmax(fscore)
    optimal_threshold = thresholds[ix] if ix < len(thresholds) else 0.5
    print(f"Optimal threshold (val F1): {optimal_threshold:.4f}")

    with torch.no_grad():
        test_probs = torch.sigmoid(model(X_test_t.to(device))).cpu().numpy()

    p, r, _ = precision_recall_curve(y_test, test_probs)
    print(f"\nTest AUPRC: {auc(r, p):.4f}")

    print("\nClassification report (threshold=0.5):")
    print(classification_report(y_test, (test_probs > 0.5).astype(int)))

    y_pred_opt = (test_probs > optimal_threshold).astype(int)
    print(f"Classification report (threshold={optimal_threshold:.4f}):")
    print(classification_report(y_test, y_pred_opt))

    os.makedirs('./graphs', exist_ok=True)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        confusion_matrix(y_test, y_pred_opt),
        annot=True, fmt="d", cmap="Blues",
        xticklabels=["Non-Fraud", "Fraud"],
        yticklabels=["Non-Fraud", "Fraud"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix (Model v3 — Threshold: {optimal_threshold:.4f})")
    plt.tight_layout()
    plt.savefig('./graphs/model_v3_confusion.png', dpi=300)
    plt.close()

    epochs_range = range(1, len(train_losses) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('v3 — Hybrid Autoencoder + Classifier', fontsize=14, fontweight='bold')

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
    plt.savefig('./graphs/model_v3_metrics.png', dpi=300, bbox_inches='tight')
    print("Graphs saved to ./graphs/")


if __name__ == "__main__":
    main()
