# ============================================================
# Tachycardia Detection from ECG Beats
# CSV / TXT (with headers) + RECORDS limiting
# CNN + Transformer (Single-file implementation)
# ============================================================

import os
import glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# ============================================================
# CONFIGURATION
# ============================================================
DATA_DIR = "C:/kiranmayee/MTech/TachyCardia/mitbih_database"          # folder with csv/txt files
TARGET_LEN = 256           # ECG samples per beat

# LIMIT FILES HERE (file name without extension)
RECORDS = ["100", "101"]   # start small, add more later

EPOCHS = 20
BATCH_SIZE = 128
LR = 3e-4

# ============================================================
# DATASET LOADER (CSV / TXT with headers, RECORDS limited)
# ============================================================
def build_dataset(records):
    X, y = [], []

    print(f"[INFO] Loading records: {records}")

    for record in records:
        csv_file = os.path.join(DATA_DIR, f"{record}.csv")
        txt_file = os.path.join(DATA_DIR, f"{record}.txt")

        files = []
        if os.path.exists(csv_file):
            files.append(csv_file)
        if os.path.exists(txt_file):
            files.append(txt_file)

        if not files:
            print(f"[WARNING] No file found for record {record}")
            continue

        for file in files:
            print(f"[INFO] Reading {file}")

            sep = "," if file.endswith(".csv") else None
            df = pd.read_csv(file, sep=sep, engine="python")

            # Detect label column
            label_col = None
            for col in df.columns:
                if col.lower() in ["label", "class", "target", "y"]:
                    label_col = col
                    break

            if label_col is None:
                raise RuntimeError(f"No label column found in {file}")

            beat_cols = [c for c in df.columns if c != label_col]

            for _, row in df.iterrows():
                beat = row[beat_cols].values.astype(np.float32)

                if len(beat) != TARGET_LEN:
                    continue

                label = str(row[label_col]).strip()
                X.append(beat)
                y.append(label)

    X = np.array(X)
    y = np.array(y)

    print(f"[INFO] Dataset beats: {len(X)} | shape: {X.shape}")
    print(f"[INFO] Labels found: {set(y)}")

    return X, y

# ============================================================
# PYTORCH DATASET
# ============================================================
class ECGBeats(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ============================================================
# CNN + TRANSFORMER MODEL
# ============================================================
class ECGTransformer(nn.Module):
    def __init__(self, seq_len=256, num_classes=2):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=64,
            nhead=4,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=2
        )

        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        x = x.unsqueeze(1)        # [B, 1, 256]
        x = self.cnn(x)           # [B, 64, L]
        x = x.permute(0, 2, 1)    # [B, L, 64]
        x = self.transformer(x)   # [B, L, 64]
        x = x.mean(dim=1)         # Global average pooling
        return self.classifier(x)

# ============================================================
# TRAIN / EVAL FUNCTIONS
# ============================================================
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0

    for X, y in loader:
        X, y = X.to(device), y.to(device)

        optimizer.zero_grad()
        outputs = model(X)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    preds, trues = [], []

    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            outputs = model(X)
            loss = criterion(outputs, y)

            total_loss += loss.item()
            preds.extend(outputs.argmax(dim=1).cpu().numpy())
            trues.extend(y.cpu().numpy())

    return total_loss / len(loader), preds, trues

# ============================================================
# MAIN
# ============================================================
def main():
    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------
    X, y_raw = build_dataset(RECORDS)

    # --------------------------------------------------------
    # BINARY TACHYCARDIA MAPPING
    # Tachycardia: F, S, V
    # Non-Tachycardia: N, Q
    # --------------------------------------------------------
    tachy_map = {'F': 1, 'S': 1, 'V': 1, 'N': 0, 'Q': 0}
    y = np.array([tachy_map[l] for l in y_raw])

    # --------------------------------------------------------
    # NORMALIZATION
    # --------------------------------------------------------
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # --------------------------------------------------------
    # TRAIN / VALIDATION SPLIT
    # --------------------------------------------------------
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # --------------------------------------------------------
    # DATALOADERS
    # --------------------------------------------------------
    train_ds = ECGBeats(X_train, y_train)
    val_ds = ECGBeats(X_val, y_val)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ECGTransformer(seq_len=TARGET_LEN, num_classes=2).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR)

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, preds, trues = eval_epoch(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch:02d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f}"
        )

    # --------------------------------------------------------
    # FINAL RESULTS
    # --------------------------------------------------------
    print("\nClassification Report:")
    print(classification_report(
        trues, preds,
        target_names=["Non-Tachycardia", "Tachycardia"]
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(trues, preds))

# ============================================================
# ENTRY POINT
# ============================================================
if __name__ == "__main__":
    main()
