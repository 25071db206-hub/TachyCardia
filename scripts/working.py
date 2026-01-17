import os
import numpy as np
import pandas as pd
from scipy.signal import resample
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim

# =========================
# Config
# =========================
DATA_DIR = r"C:/kiranmayee/MTech/TachyCardia/mitbih_database"
# RECORDS = ['100','101','102','103','104','105','106','107','108','109',
#            '111','112','113','114','115','116','117','118','119','121',
#            '122','123','124','200','201','202','203','205','207','208',
#            '209','210','212','213','214','215','217','219','220','221',
#            '222','223','228','230','231','232','233','234']
RECORDS = ['100', '101', '102']

# Beat window and model sequence length
WINDOW_LEFT = 100    # samples before R-peak
WINDOW_RIGHT = 200   # samples after R-peak
TARGET_LEN = 256     # resample each beat to fixed length

# Label mapping (simplified AAMI)
AAMI_MAP = {
    'N': 'N', 'L': 'N', 'R': 'N', 'e': 'N', 'j': 'N',
    'A': 'S', 'a': 'S', 'J': 'S', 'S': 'S',
    'V': 'V', 'E': 'V',
    'F': 'F',
    '/': 'Q', 'f': 'Q', 'Q': 'Q'
}

# =========================
# Data loading helpers
# =========================
def load_signal_csv(record_id):
    """
    Expects a file like '100.csv' with one column of ECG samples.
    If your CSV has headers or multiple columns, adjust accordingly.
    """
    path = os.path.join(DATA_DIR, f"{record_id}.csv")
    df = pd.read_csv(path)  # let pandas read header
    # If your signal column is named "value" or similar, select it:
    if "value" in df.columns:
        sig = df["value"].values.astype(np.float32)
    else:
        # fallback: take the last column
        sig = df.iloc[:, -1].values.astype(np.float32)
    return sig


def load_annotations_txt(record_id):
    """
    Expects a file like '100annotations.txt' with two columns:
    sample_index, symbol
    No header. Adjust parsing if your format differs.
    """
    path = os.path.join(DATA_DIR, f"{record_id}annotations.txt")
    r_peaks, symbols = [], []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("Time"):  # skip header
                continue
            parts = line.split()
            try:
                # second column is sample index
                sample = int(parts[1])
                # third column is like "(N", "(V", "(SBR"
                symbol = parts[2].strip("()")  # remove parentheses
                r_peaks.append(sample)
                symbols.append(symbol)
            except Exception as e:
                # skip malformed lines
                continue
    return np.array(r_peaks, dtype=int), np.array(symbols, dtype=str)


def extract_beats(signal, r_peaks, symbols):
    beats, labels = [], []
    for rp, sym in zip(r_peaks, symbols):
        # Map to AAMI class; skip unknown symbols
        if sym not in AAMI_MAP:
            continue
        start = rp - WINDOW_LEFT
        end = rp + WINDOW_RIGHT
        if start < 0 or end > len(signal):
            continue
        beat = signal[start:end]
        # Resample to fixed length
        beat = resample(beat, TARGET_LEN).astype(np.float32)
        beats.append(beat)
        labels.append(AAMI_MAP[sym])
    if len(beats) == 0:
        return np.empty((0, TARGET_LEN), dtype=np.float32), np.array([], dtype=str)
    return np.stack(beats), np.array(labels)

def build_dataset(records):
    X_all, y_all = [], []
    missing = []
    for rid in records:
        sig_path = os.path.join(DATA_DIR, f"{rid}.csv")
        ann_path = os.path.join(DATA_DIR, f"{rid}annotations.txt")
        if not (os.path.exists(sig_path) and os.path.exists(ann_path)):
            missing.append(rid)
            continue
        try:
            signal = load_signal_csv(rid)
            r_peaks, symbols = load_annotations_txt(rid)
            X, y = extract_beats(signal, r_peaks, symbols)
            if len(y) > 0:
                X_all.append(X)
                y_all.append(y)
        except Exception as e:
            print(f"[WARN] Skipping {rid}: {e}")
            continue
    if len(X_all) == 0:
        raise RuntimeError("No beats extracted—check file formats and paths.")
    X_all = np.concatenate(X_all, axis=0)
    y_all = np.concatenate(y_all, axis=0)
    if missing:
        print(f"[INFO] Missing files for records: {missing}")
    print(f"[INFO] Dataset beats: {len(y_all)} | shape: {X_all.shape}")
    return X_all, y_all

# =========================
# PyTorch dataset
# =========================
class ECGBeats(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        # [L] -> [C=1, L]
        return torch.tensor(self.X[idx]).unsqueeze(0), torch.tensor(self.y[idx])

# =========================
# Transformer model
# =========================
class ECGTransformer(nn.Module):
    def __init__(self,
                 in_channels=1,
                 seq_len=256,
                 patch_size=8,
                 embed_dim=128,
                 num_heads=4,
                 depth=4,
                 num_classes=5,
                 dropout=0.1):
        super().__init__()
        assert seq_len % patch_size == 0
        self.num_patches = seq_len // patch_size

        # Patch embedding: Conv1d to tokens
        self.patch_embed = nn.Conv1d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

        # Class token + positional embeddings
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim*4,
            dropout=dropout, batch_first=True, activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        # x: [B, C=1, L]
        x = self.patch_embed(x)      # [B, E, P]
        x = x.transpose(1, 2)        # [B, P, E]
        B = x.size(0)
        cls = self.cls_token.expand(B, -1, -1)  # [B, 1, E]
        x = torch.cat([cls, x], dim=1)          # [B, P+1, E]
        x = x + self.pos_embed
        x = self.transformer(x)                 # [B, P+1, E]
        cls_out = self.norm(x[:, 0])            # [B, E]
        logits = self.head(cls_out)             # [B, num_classes]
        return logits

# =========================
# Main
# =========================
def main():
    # 1) Build dataset
    X, y = build_dataset(RECORDS)

    # 2) Standardize per beat
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # 3) Encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    classes = list(le.classes_)
    print(f"[INFO] Classes: {classes}")

    # 4) Train/val split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    # 5) Dataloaders
    train_ds = ECGBeats(X_train, y_train)
    val_ds   = ECGBeats(X_val, y_val)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=2)
    val_loader   = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=2)

    # 6) Model, loss, optimizer
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_classes = len(classes)
    model = ECGTransformer(seq_len=TARGET_LEN, num_classes=num_classes).to(device)

    # Optional: class weights for imbalance
    class_counts = np.bincount(y_enc)
    class_weights = torch.tensor((class_counts.max() / np.maximum(class_counts, 1)), dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)

    # 7) Training/evaluation loops
    def train_epoch(loader):
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
        return total_loss / len(loader.dataset)

    def eval_epoch(loader):
        model.eval()
        total_loss = 0.0
        preds, trues = [], []
        with torch.no_grad():
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                total_loss += loss.item() * xb.size(0)
                preds.append(logits.argmax(dim=1).cpu().numpy())
                trues.append(yb.cpu().numpy())
        preds = np.concatenate(preds)
        trues = np.concatenate(trues)
        return total_loss / len(loader.dataset), preds, trues

    EPOCHS = 20
    for epoch in range(1, EPOCHS+1):
        tr_loss = train_epoch(train_loader)
        val_loss, preds, trues = eval_epoch(val_loader)
        scheduler.step()
        print(f"Epoch {epoch:02d} | train loss: {tr_loss:.4f} | val loss: {val_loss:.4f}")

    print("Classes:", classes)
    print(classification_report(trues, preds, target_names=classes))
    print("Confusion matrix:\n", confusion_matrix(trues, preds))

if __name__ == "__main__":
    main()