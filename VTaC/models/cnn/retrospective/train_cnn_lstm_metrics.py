import os
import sys
import numpy as np
import random
import torch
import torch.nn as nn
import torch.utils.checkpoint as cp
import sklearn.metrics
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools import Dataset_train

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG  (tune these first if you still hit OOM)
# ─────────────────────────────────────────────────────────────────────────────
SEQ_SUBSAMPLE   = 10      # keep every Nth timestep  →  90000 → 9000 steps
                          # raise to 20/30 if still OOM, lower to 5 for more detail
BATCH_SIZE      = 8       # 4 GB GPU — keep small
EPOCHS          = 80
LR              = 1e-3
WEIGHT_DECAY    = 1e-4
ES_PATIENCE     = 12      # early-stopping patience (epochs)

# ─────────────────────────────────────────────────────────────────────────────
# 1. SEED
# ─────────────────────────────────────────────────────────────────────────────
def set_seed(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

# ─────────────────────────────────────────────────────────────────────────────
# 2. MODEL  (gradient-checkpointed LSTM to save activation memory)
# ─────────────────────────────────────────────────────────────────────────────
class CNN_LSTM(nn.Module):
    def __init__(self, input_channels=4):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(input_channels, 16, kernel_size=7, padding=3, stride=2),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),                     # /4 total from input
            nn.Conv1d(16, 32, kernel_size=5, padding=2, stride=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),                     # /16 total from input
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(256),           # fixed output length regardless of input
        )
        # after AdaptiveAvgPool1d(256): sequence length = 256, features = 64
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            dropout=0.3,
        )
        self.head = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(128, 1),
        )

    def _lstm_forward(self, x):
        out, _ = self.lstm(x)
        return out

    def forward(self, x):
        # x: (B, 4, T)
        cnn_out  = self.cnn(x)                    # (B, 64, 256)
        lstm_in  = cnn_out.permute(0, 2, 1)       # (B, 256, 64)
        # gradient checkpointing: recompute activations on backward instead of storing
        lstm_out = cp.checkpoint(self._lstm_forward, lstm_in, use_reentrant=False)
        last     = lstm_out[:, -1, :]             # (B, 128)
        return self.head(last)                    # (B, 1)

# ─────────────────────────────────────────────────────────────────────────────
# 3. DATA LOADING  (subsample the time axis to fit in 4 GB VRAM)
# ─────────────────────────────────────────────────────────────────────────────
def load_data():
    here     = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.normpath(os.path.join(here, "..", "..", "..", "data", "out", "sample-norm"))

    zero_nans = lambda x: torch.nan_to_num(x, 0)
    trainset_x, trainset_y, _ = torch.load(
        os.path.join(data_dir, "train.pt"), map_location='cpu', weights_only=False)
    valset_x, valset_y, _     = torch.load(
        os.path.join(data_dir, "val.pt"),   map_location='cpu', weights_only=False)

    # ── subsample along the time axis ─────────────────────────────────────
    T_orig = trainset_x.shape[2]
    print(f"Original sequence length : {T_orig}")
    print(f"After subsampling (1/{SEQ_SUBSAMPLE}): {T_orig // SEQ_SUBSAMPLE}")

    trainset_x = trainset_x[:, :, ::SEQ_SUBSAMPLE]
    valset_x   = valset_x[:,   :, ::SEQ_SUBSAMPLE]

    trainset_x = torch.clamp(zero_nans(trainset_x), -10.0, 10.0)
    valset_x   = torch.clamp(zero_nans(valset_x),   -10.0, 10.0)

    n_pos = int((trainset_y == 1).sum())
    n_neg = int((trainset_y == 0).sum())
    print(f"\nTrain shape  : {trainset_x.shape}")
    print(f"Val   shape  : {valset_x.shape}")
    print(f"Class dist   : pos={n_pos}  neg={n_neg}  ratio={n_neg/max(n_pos,1):.2f}:1\n")

    loader_kw    = dict(batch_size=BATCH_SIZE, num_workers=0, pin_memory=True)
    train_loader = DataLoader(Dataset_train(trainset_x, trainset_y), shuffle=True,  **loader_kw)
    val_loader   = DataLoader(Dataset_train(valset_x,   valset_y),   shuffle=False, **loader_kw)

    return train_loader, val_loader, n_pos, n_neg

# ─────────────────────────────────────────────────────────────────────────────
# 4. METRICS
# ─────────────────────────────────────────────────────────────────────────────
def calculate_all_metrics(y_true, y_pred_probs, threshold=0.5):
    y_pred = (y_pred_probs >= threshold).astype(int)
    tn, fp, fn, tp = sklearn.metrics.confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()

    denom       = tp + fp + 5 * fn
    custom      = (tp / denom) * 100      if denom > 0          else 0.0
    sensitivity = (tp / (tp + fn)) * 100  if (tp + fn) > 0      else 0.0
    specificity = (tn / (tn + fp)) * 100  if (tn + fp) > 0      else 0.0
    precision   = (tp / (tp + fp)) * 100  if (tp + fp) > 0      else 0.0
    f1          = (2 * precision * sensitivity / (precision + sensitivity)
                   if (precision + sensitivity) > 0 else 0.0)
    auc         = float(sklearn.metrics.roc_auc_score(y_true, y_pred_probs))
    return auc, custom, sensitivity, specificity, precision, f1

def find_best_threshold(y_true, y_pred_probs):
    best_score, best_t = -1, 0.5
    for t in np.arange(0.05, 0.95, 0.01):
        y_pred = (y_pred_probs >= t).astype(int)
        tn, fp, fn, tp = sklearn.metrics.confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
        denom = tp + fp + 5 * fn
        score = (tp / denom) * 100 if denom > 0 else 0.0
        if score > best_score:
            best_score, best_t = score, t
    return best_t, best_score

# ─────────────────────────────────────────────────────────────────────────────
# 5. TRAINING
# ─────────────────────────────────────────────────────────────────────────────
def train_one_run(seed, train_loader, val_loader, device, n_pos, n_neg):
    set_seed(seed)

    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32).to(device)
    print(f"pos_weight = {pos_weight.item():.2f}")

    model     = CNN_LSTM(input_channels=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5)

    best_val_loss  = float('inf')
    best_weights   = None
    patience_count = 0

    for epoch in range(EPOCHS):
        # ── train ──────────────────────────────────────────────────────────
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device).unsqueeze(1).float()
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
            torch.cuda.empty_cache()   # reduce fragmentation on small GPU
        train_loss /= len(train_loader)

        # ── validate ───────────────────────────────────────────────────────
        model.eval()
        val_loss, y_true_all, y_pred_all = 0.0, [], []
        with torch.no_grad():
            for x, y in val_loader:
                x, yg   = x.to(device), y.to(device).unsqueeze(1).float()
                out      = model(x)
                val_loss += criterion(out, yg).item()
                y_true_all.append(y.numpy())
                y_pred_all.append(torch.sigmoid(out).cpu().numpy().ravel())
        val_loss /= len(val_loader)

        y_true = np.concatenate(y_true_all)
        y_prob = np.concatenate(y_pred_all)
        try:
            auc = sklearn.metrics.roc_auc_score(y_true, y_prob)
        except ValueError:
            auc = 0.5

        lr_now = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1:3d}/{EPOCHS} | "
              f"train={train_loss:.4f} | val={val_loss:.4f} | "
              f"AUC={auc:.4f} | lr={lr_now:.2e}")

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss  = val_loss
            patience_count = 0
            best_weights   = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_count += 1
            if patience_count >= ES_PATIENCE:
                print(f"\nEarly stopping at epoch {epoch+1}.")
                break

    # ── restore best and final evaluate ───────────────────────────────────
    model.load_state_dict(best_weights)
    model.eval()
    y_true_all, y_pred_all = [], []
    with torch.no_grad():
        for x, y in val_loader:
            out = model(x.to(device))
            y_true_all.append(y.numpy())
            y_pred_all.append(torch.sigmoid(out).cpu().numpy().ravel())

    y_true = np.concatenate(y_true_all)
    y_prob = np.concatenate(y_pred_all)

    best_thresh, _ = find_best_threshold(y_true, y_prob)
    print(f"Optimal threshold = {best_thresh:.2f}")
    return calculate_all_metrics(y_true, y_prob, threshold=best_thresh)

# ─────────────────────────────────────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("GPU not found.")

    # Reduces VRAM fragmentation on small GPUs
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    device = torch.device("cuda")
    print(f"GPU : {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB\n")

    train_loader, val_loader, n_pos, n_neg = load_data()

    auc, score, sens, spec, prec, f1 = train_one_run(
        42, train_loader, val_loader, device, n_pos, n_neg)

    print("\n" + "=" * 50)
    print("FINAL METRICS")
    print("=" * 50)
    print(f"Custom Clinical Score : {score:.2f}%")
    print(f"Sensitivity (Recall)  : {sens:.2f}%")
    print(f"Specificity (TNR)     : {spec:.2f}%")
    print(f"Precision (PPV)       : {prec:.2f}%")
    print(f"F1-Score              : {f1:.2f}%")
    print(f"AUC                   : {auc:.4f}")
    print("=" * 50)