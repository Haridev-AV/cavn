"""
stat_tests.py
Statistical comparison of two CNN model configurations using repeated runs.

Run from project root:
    python VTaC/models/cnn/retrospective/stat_tests.py

Data expected at:
    <project_root>/data/out/sample-norm/train.pt
    <project_root>/data/out/sample-norm/val.pt
"""

import os
import sys
import json
import random

import numpy as np
import torch
import torch.nn as nn
import sklearn.metrics
from torch.utils.data import DataLoader
from scipy import stats

# ── make sure project modules are importable ─────────────────────────────────
here = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.normpath(os.path.join(here, "..", "..", "..", ".."))
sys.path.insert(0, repo_root)

from VTaC.models.cnn.realtime.nets import CNNClassifier
from VTaC.models.cnn.realtime import tools as cnn_tools
from VTaC.models.hybrid.realtime.nets import HybridCAVN
from VTaC.models.hybrid.realtime import tools as hybrid_tools


# ─────────────────────────────────────────────────────────────────────────────
# 1. DETERMINISTIC SEED UTILITY
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int):
    """Set all RNG seeds for full reproducibility (mirrors train.py)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ─────────────────────────────────────────────────────────────────────────────
# 2. DATA LOADING  (mirrors train.py exactly)
# ─────────────────────────────────────────────────────────────────────────────

def load_data(batch_size: int = 32):
    """
    Load train / val splits from the same .pt files used in train.py.
    Returns (train_loader, val_loader, num_channels).

    stat_tests.py lives at:
        <root>/VTaC/models/cnn/retrospective/stat_tests.py
    so we walk up 3 levels to reach <root>.
    """
    here     = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.normpath(os.path.join(here, "..", "..", "..", "data", "out", "sample-norm"))

    zero_nans = lambda x: torch.nan_to_num(x, 0)

    trainset_x, trainset_y, _ = torch.load(os.path.join(data_dir, "train.pt"), weights_only=False)
    valset_x,   valset_y,   _ = torch.load(os.path.join(data_dir, "val.pt"), weights_only=False)

    trainset_x = zero_nans(trainset_x)
    valset_x   = zero_nans(valset_x)

    trainset_x = torch.clamp(trainset_x, min=-10.0, max=10.0)
    valset_x   = torch.clamp(valset_x, min=-10.0, max=10.0)

    num_channels = trainset_x.shape[1]   # 4 in your dataset

    loader_params = {"batch_size": batch_size, "shuffle": False, "num_workers": 0}
    train_loader  = DataLoader(cnn_tools.Dataset_train(trainset_x, trainset_y), **loader_params)
    val_loader    = DataLoader(cnn_tools.Dataset_train(valset_x,   valset_y),   **loader_params)

    return train_loader, val_loader, num_channels


# ─────────────────────────────────────────────────────────────────────────────
# 3. SINGLE TRAINING RUN
# ─────────────────────────────────────────────────────────────────────────────

def train_one_model(
    seed,
    model_creator,
    train_loader,
    val_loader,
    device,
    train_fn,
    eval_fn,
    lr: float           = 1e-4,
    weight_decay: float = 0.005,
    epochs: int         = 50,
    dl_weight: float    = 1.0,
    pos_weight: float   = 1.0,
    patience: int       = 8,
) -> float:
    """
    Train one model from scratch with a fixed seed and return validation AUC.
    Uses early stopping based on validation AUC with given patience.
    Uses the provided train/eval functions for the selected model type.
    """
    set_seed(seed)

    model = model_creator().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_ce = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight]).to(device)
    )

    best_auc = 0.0
    patience_counter = 0
    best_model_state = None

    # ── training loop with early stopping ───────────────────────────────────
    for epoch in range(epochs):
        model.train()
        for batch_idx, (x, y) in enumerate(train_loader):
            loss, differ_loss, _, _ = train_fn((x, y), model, loss_ce, device, weight=dl_weight)
            total = loss + differ_loss
            optimizer.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            print(f"Epoch {epoch} | Batch {batch_idx}/{len(train_loader)} | Loss: {total.item():.4f}")

        # ── validation ─────────────────────────────────────────────────────
        model.eval()
        y_true_all, y_pred_all = [], []
        with torch.no_grad():
            for x, y in val_loader:
                _, y_pred_batch, y_true_batch = eval_fn((x, y), model, loss_ce, device)
                y_true_all.append(y_true_batch.detach().cpu().numpy())
                y_pred_all.append(torch.sigmoid(y_pred_batch).detach().cpu().numpy())

        y_true = np.concatenate(y_true_all, axis=0).ravel()
        y_pred = np.concatenate(y_pred_all, axis=0).ravel()
        current_auc = float(sklearn.metrics.roc_auc_score(y_true, y_pred))

        # ── early stopping check ───────────────────────────────────────────
        if current_auc > best_auc:
            best_auc = current_auc
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1

        print(f"Epoch {epoch} | Val AUC: {current_auc:.4f} | Best: {best_auc:.4f} | Patience: {patience_counter}/{patience}")

        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch} (patience exceeded)")
            break

    # Load best model state for final evaluation
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # ── final validation with best model ───────────────────────────────────
    model.eval()
    y_true_all, y_pred_all = [], []
    with torch.no_grad():
        for x, y in val_loader:
            _, y_pred_batch, y_true_batch = eval_fn((x, y), model, loss_ce, device)
            y_true_all.append(y_true_batch.detach().cpu().numpy())
            y_pred_all.append(torch.sigmoid(y_pred_batch).detach().cpu().numpy())

    y_true = np.concatenate(y_true_all, axis=0).ravel()
    y_pred = np.concatenate(y_pred_all, axis=0).ravel()
    return float(sklearn.metrics.roc_auc_score(y_true, y_pred))


# ─────────────────────────────────────────────────────────────────────────────
# 4. REPEATED EXPERIMENT
# ─────────────────────────────────────────────────────────────────────────────

def repeated_experiment(
    model_factory,
    train_fn,
    eval_fn,
    bs: int      = 32,
    repeats: int = 20,
    patience: int = 8,
    **train_kwargs,
) -> list:
    """
    Run `repeats` independent training runs (seeds 42 … 42+repeats-1).
    Data is loaded once so both models always see identical splits.
    """
    train_loader, val_loader, num_channels = load_data(batch_size=bs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        raise RuntimeError("🚨 NO GPU DETECTED! Stopping the script instead of using CPU.")

    device = torch.device("cuda")
    print(f"✅ CONFIRMED: Running on {torch.cuda.get_device_name(0)}")

    scores = []
    for i, seed in enumerate(range(42, 42 + repeats)):
        score = train_one_model(
            seed,
            lambda: model_factory(num_channels),
            train_loader,
            val_loader,
            device,
            train_fn,
            eval_fn,
            patience=patience,
            **train_kwargs,
        )
        scores.append(score)
        print(f"  run {i+1:>2}/{repeats}  seed={seed}  auc={score:.4f}")

    return scores


# ─────────────────────────────────────────────────────────────────────────────
# 5. STATISTICS
# ─────────────────────────────────────────────────────────────────────────────

def summarize_results(scores: list, bootstrap: bool = True, n_boot: int = 10_000) -> dict:
    """
    Returns mean ± SE ± 95% CI (analytical t-distribution).
    Optionally adds a bootstrap 95% CI.
    """
    arr    = np.array(scores)
    n      = len(arr)
    mean   = arr.mean()
    std    = arr.std(ddof=1)
    se     = std / np.sqrt(n)
    t_crit = stats.t.ppf(0.975, df=n - 1)

    result = {
        "n":         n,
        "mean":      round(float(mean), 6),
        "std":       round(float(std),  6),
        "se":        round(float(se),   6),
        "ci95_low":  round(float(mean - t_crit * se), 6),
        "ci95_high": round(float(mean + t_crit * se), 6),
        "min":       round(float(arr.min()), 6),
        "max":       round(float(arr.max()), 6),
    }

    if bootstrap:
        rng        = np.random.default_rng(0)
        boot_means = [rng.choice(arr, size=n, replace=True).mean()
                      for _ in range(n_boot)]
        result["boot_ci95_low"]  = round(float(np.percentile(boot_means, 2.5)),  6)
        result["boot_ci95_high"] = round(float(np.percentile(boot_means, 97.5)), 6)

    return result


def cohens_d(a: list, b: list) -> float:
    a, b   = np.array(a), np.array(b)
    pooled = np.sqrt((a.std(ddof=1) ** 2 + b.std(ddof=1) ** 2) / 2)
    return float((a.mean() - b.mean()) / pooled)


def paired_test(scores_a: list, scores_b: list) -> dict:
    """Paired t-test, Wilcoxon signed-rank test, and Cohen's d."""
    a, b        = np.array(scores_a), np.array(scores_b)
    t_stat, t_p = stats.ttest_rel(a, b)
    w_stat, w_p = stats.wilcoxon(a, b)
    d           = cohens_d(a, b)

    if   t_p < 0.05 and d > 0:
        interpretation = "Model A significantly better"
    elif t_p < 0.05 and d < 0:
        interpretation = "Model B significantly better"
    else:
        interpretation = "No significant difference"

    return {
        "paired_ttest_stat": round(float(t_stat), 6),
        "paired_ttest_p":    round(float(t_p),    6),
        "wilcoxon_stat":     round(float(w_stat),  6),
        "wilcoxon_p":        round(float(w_p),     6),
        "cohens_d":          round(d,               6),
        "interpretation":    interpretation,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 6. EXPORT
# ─────────────────────────────────────────────────────────────────────────────

def export_results(
    scores_a, scores_b,
    summary_a, summary_b,
    comparison,
    out_path: str = None,
):
    if out_path is None:
        # Saves to:  <retrospective>/results/stat_tests.json
        here     = os.path.dirname(os.path.abspath(__file__))
        out_path = os.path.join(here, "logs", "stat_tests.json")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    payload = {
        "model_A":   {"scores": scores_a, "summary": summary_a},
        "model_B":   {"scores": scores_b, "summary": summary_b},
        "comparison": comparison,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\nResults saved → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 7. MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    REPEATS = 20

    def cnn_baseline_factory(num_channels):
        return CNNClassifier(
            inputs=num_channels,
            window_sizes=[25, 50, 100, 150],
            dropout=0.5,
        )

    def hybrid_cavn_factory(num_channels):
        cnn_backbone = CNNClassifier(
            inputs=num_channels,
            window_sizes=[25, 50, 100, 150],
            dropout=0.5,
        )
        return HybridCAVN(cnn_backbone, num_context_features=4)

    # ── Baseline CNN vs Hybrid CAVN ────────────────────────────────────────
    print("=" * 55)
    print("Baseline CNN")
    print("=" * 55)
    scores_A = repeated_experiment(
        model_factory=cnn_baseline_factory,
        train_fn=cnn_tools.train_model,
        eval_fn=cnn_tools.eval_model,
        bs=32,
        repeats=REPEATS,
        patience=8,
    )

    print("=" * 55)
    print("Hybrid CAVN")
    print("=" * 55)
    scores_B = repeated_experiment(
        model_factory=hybrid_cavn_factory,
        train_fn=hybrid_tools.train_model,
        eval_fn=hybrid_tools.eval_model,
        bs=32,
        repeats=REPEATS,
        patience=8,
    )

    # ── Summaries ──────────────────────────────────────────────────────────
    summary_A = summarize_results(scores_A)
    summary_B = summarize_results(scores_B)
    comparison = paired_test(scores_A, scores_B)

    # ── Print report ───────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("RESULTS")
    print("=" * 55)

    for name, s in [("Baseline CNN", summary_A), ("Hybrid CAVN", summary_B)]:
        print(f"\n{name}")
        print(f"  mean  = {s['mean']:.4f}")
        print(f"  std   = {s['std']:.4f}")
        print(f"  SE    = {s['se']:.4f}")
        print(f"  95%CI = [{s['ci95_low']:.4f}, {s['ci95_high']:.4f}]  (t-dist)")
        if "boot_ci95_low" in s:
            print(f"  95%CI = [{s['boot_ci95_low']:.4f}, {s['boot_ci95_high']:.4f}]  (bootstrap)")
        print(f"  range = [{s['min']:.4f}, {s['max']:.4f}]")

    print("\nComparison")
    print(f"  paired t-test : t={comparison['paired_ttest_stat']:.4f}  "
          f"p={comparison['paired_ttest_p']:.4f}")
    print(f"  Wilcoxon      : W={comparison['wilcoxon_stat']:.1f}  "
          f"p={comparison['wilcoxon_p']:.4f}")
    print(f"  Cohen's d     : {comparison['cohens_d']:.4f}")
    print(f"  → {comparison['interpretation']}")

    # ── Export ─────────────────────────────────────────────────────────────
    export_results(scores_A, scores_B, summary_A, summary_B, comparison)