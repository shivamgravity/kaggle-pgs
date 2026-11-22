#!/usr/bin/env python3
"""
Build Kaggle GPU Notebook for Exp 9: Hard-Negative / Stealth Fraud Contrastive Specialist.
Designed to pierce the 0.9526 CV ceiling by focusing high gradient energy on hard-to-detect frauds.
Features:
  - Binary Focal Loss with Logits (gamma=3.0, alpha=0.75) suppressing easy negatives by 100x
  - Rich Digit & Interaction Representation (decimals, cyclic time, joint cross-terms)
  - Deep Pre-Activation Tabular ResNet with learned Entity Embeddings and LayerNorm
  - Stratified 5-Fold validation with AMP FP16 on Tesla GPU
  - ZALL_6 deterministic zero-fraud manifold calibration
  - Exports: submission.csv, oof_stealth_specialist.npy, test_stealth_specialist.npy
"""

from pathlib import Path
import nbformat as nbf

def build_exp9_notebook():
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10.12"
        }
    }

    cells = []

    # Cell 1: Markdown Header
    cells.append(nbf.v4.new_markdown_cell("""# PGS Season 6 Episode 11: Hard-Negative / Stealth Fraud Specialist (Exp 9)
### Objective:
Breakthrough against the **`0.9526` CV Wall** by targeting the ~2,500 "stealth frauds" that masquerade as ordinary legitimate transactions.

### Architecture:
1. **Loss Function**: Binary Focal Loss with Logits:
   $$\\mathcal{L}_{\\text{focal}} = -\\alpha_t (1 - p_t)^\\gamma \\log(p_t), \\quad \\gamma=3.0$$
   Suppresses gradients from easy negatives while magnifying gradients on hard-to-detect false negatives.
2. **Feature Engineering**:
   - 1D Digit extractions (cents, floor, ten, dec, leading digits)
   - Synthetic generator decimal residues (`risk % 1.0`, `velocity % 1.0`, `amount % 1.0`)
   - Joint interaction pairs (`merchant_risk * velocity`, `cvv_retries * disputes`)
   - Cyclic sin/cos encodings for hours and weekdays
3. **Neural Backbone**:
   - Pre-Activation Tabular ResNet with learned categorical entity embeddings, LayerNorm, and SiLU activations.
4. **Validation & Output**:
   - 5-Fold Stratified CV with AMP (FP16) on GPU.
   - Manifold calibration (`ZALL_6`).
"""))

    # Cell 2: Setup & Environment
    cells.append(nbf.v4.new_code_cell("""# Step 1: Environment & Setup
import os
import gc
import glob
import time
import math
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler

warnings.filterwarnings('ignore')

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

seed_everything(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"PyTorch version: {torch.__version__}")
print(f"Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
"""))

    # Cell 3: Load Data
    cells.append(nbf.v4.new_code_cell("""# Step 2: Load Competition Data
train_candidates = (
    glob.glob('/kaggle/input/**/train.csv', recursive=True)
    + glob.glob('**/train.csv', recursive=True)
    + glob.glob('../../dataset/train.csv')
    + glob.glob('pgs-s6e11/dataset/train.csv')
)
test_candidates = (
    glob.glob('/kaggle/input/**/test.csv', recursive=True)
    + glob.glob('**/test.csv', recursive=True)
    + glob.glob('../../dataset/test.csv')
    + glob.glob('pgs-s6e11/dataset/test.csv')
)
sub_candidates = (
    glob.glob('/kaggle/input/**/sample_submission.csv', recursive=True)
    + glob.glob('**/sample_submission.csv', recursive=True)
    + glob.glob('../../dataset/sample_submission.csv')
    + glob.glob('pgs-s6e11/dataset/sample_submission.csv')
)

assert train_candidates, "train.csv not found!"
assert test_candidates, "test.csv not found!"
assert sub_candidates, "sample_submission.csv not found!"

train_path = train_candidates[0]
test_path = test_candidates[0]
sub_path = sub_candidates[0]

print(f"Loading train from: {train_path}")
print(f"Loading test from:  {test_path}")

tr = pd.read_csv(train_path)
te = pd.read_csv(test_path)
sample_sub = pd.read_csv(sub_path)

TARGET = "is_fraud"
y = tr[TARGET].astype(int).values
NTR, NTE = len(tr), len(te)
print(f"Train samples: {NTR:,} | Test samples: {NTE:,} | Frauds: {y.sum():,} ({y.mean():.4%})")
"""))

    # Cell 4: Feature Engineering
    cells.append(nbf.v4.new_code_cell("""# Step 3: Feature Engineering for Stealth Fraud Detection
full = pd.concat([tr.drop(columns=[TARGET], errors='ignore'), te], ignore_index=True)

# 1. Categorical and Discrete Columns
CATS = ["merchant_category", "card_type", "auth_method", "channel", "device_type",
        "cvv_retry_count", "prior_disputes", "day_of_week"]
FLAGS = ["is_foreign_transaction", "is_new_merchant", "used_vpn",
         "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]

for c in FLAGS:
    full[c] = full[c].astype("int8")

# 2. Continuous Features & Decimal Residues
FLOATS = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
          "card_age_months", "customer_age", "account_balance_usd", "velocity_score", "merchant_risk_score"]

# Decimal residues (generator micro-artifacts)
full["dec_amount"] = full["amount_usd"] % 1.0
full["dec_mr"] = full["merchant_risk_score"] % 1.0
full["dec_vel"] = full["velocity_score"] % 1.0
full["cents_amount"] = (np.round(full["amount_usd"] * 100) % 100).astype(int)

# Multiplicative interactions
full["mr_x_vel"] = full["merchant_risk_score"] * full["velocity_score"]
full["retries_x_disputes"] = full["cvv_retry_count"] * full["prior_disputes"]
full["amt_per_txn24"] = full["amount_usd"] / (full["txn_count_last_24h"] + 1.0)

# Cyclic time encodings
full["sin_hour"] = np.sin(2 * np.pi * full["time_of_day_hour"] / 24.0)
full["cos_hour"] = np.cos(2 * np.pi * full["time_of_day_hour"] / 24.0)
full["sin_day"] = np.sin(2 * np.pi * full["day_of_week"] / 7.0)
full["cos_day"] = np.cos(2 * np.pi * full["day_of_week"] / 7.0)

# Digit length features
for c in ["amount_usd", "account_balance_usd"]:
    i = pd.Series(np.floor(full[c].values).astype(np.int64)).astype(str)
    full[f"len_{c}"] = i.str.len().values

# Categorical encoders
cat_encoders = {}
cat_dims = []
for c in CATS:
    categories = full[c].astype(str).unique()
    mapping = {val: idx for idx, val in enumerate(categories)}
    cat_encoders[c] = mapping
    cat_dims.append(len(categories))
    full[c] = full[c].astype(str).map(mapping).values

NUM_COLS = [c for c in full.columns if c not in CATS and c != "id"]
print(f"Engineered {len(NUM_COLS)} continuous/flag features and {len(CATS)} categorical embeddings.")

X_cat_all = full[CATS].values.astype(np.int64)
scaler_num = StandardScaler()
X_num_all = scaler_num.fit_transform(full[NUM_COLS].values.astype(np.float32))

X_cat_tr, X_cat_te = X_cat_all[:NTR], X_cat_all[NTR:]
X_num_tr, X_num_te = X_num_all[:NTR], X_num_all[NTR:]
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(NTR), y))
"""))

    # Cell 5: Focal Loss & Pre-Activation ResNet Model
    cells.append(nbf.v4.new_code_cell("""# Step 4: Focal Loss & Pre-Activation ResNet Model

class BinaryFocalLossWithLogits(nn.Module):
    \"\"\"
    Focal Loss: -alpha * (1 - pt)^gamma * log(pt)
    When gamma=3.0, easy negatives (pt ~ 0.98) are suppressed by 0.02^3 = 0.000008,
    forcing gradients to concentrate entirely on hard false negatives.
    \"\"\"
    def __init__(self, alpha=0.75, gamma=3.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1 - targets) * (1 - probs)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        loss = alpha_t * ((1.0 - pt) ** self.gamma) * bce
        if self.reduction == 'mean':
            return loss.mean()
        return loss.sum()

class TabularDataset(Dataset):
    def __init__(self, x_cat, x_num, y=None):
        self.x_cat = torch.tensor(x_cat, dtype=torch.long)
        self.x_num = torch.tensor(x_num, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32) if y is not None else None

    def __len__(self):
        return len(self.x_num)

    def __getitem__(self, idx):
        if self.y is not None:
            return self.x_cat[idx], self.x_num[idx], self.y[idx]
        return self.x_cat[idx], self.x_num[idx]

class PreActResBlock(nn.Module):
    def __init__(self, dim, dropout=0.15):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.act1 = nn.SiLU()
        self.linear1 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.act2 = nn.SiLU()
        self.linear2 = nn.Linear(dim, dim)

    def forward(self, x):
        res = x
        h = self.linear1(self.drop(self.act1(self.norm1(x))))
        h = self.linear2(self.drop(self.act2(self.norm2(h))))
        return res + h

class StealthResNet(nn.Module):
    def __init__(self, cat_dims, num_dim, d_model=256, n_blocks=3, dropout=0.15):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(num_classes, min(32, max(4, int(num_classes ** 0.5 * 4))))
            for num_classes in cat_dims
        ])
        total_emb_dim = sum(e.embedding_dim for e in self.embeddings)
        self.input_proj = nn.Linear(total_emb_dim + num_dim, d_model)
        
        self.blocks = nn.ModuleList([
            PreActResBlock(d_model, dropout=dropout) for _ in range(n_blocks)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.final_act = nn.SiLU()
        self.head = nn.Linear(d_model, 1)

    def forward(self, x_cat, x_num):
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        cat_feat = torch.cat(embs, dim=-1)
        feat = torch.cat([cat_feat, x_num], dim=-1)
        h = self.input_proj(feat)
        for block in self.blocks:
            h = block(h)
        h = self.final_act(self.final_norm(h))
        return self.head(h).squeeze(-1)
"""))

    # Cell 6: 5-Fold Training Loop
    cells.append(nbf.v4.new_code_cell("""# Step 5: 5-Fold Stratified Training with Focal Loss
BATCH_SIZE = 2048
EPOCHS = 8
LR = 2e-3

oof_preds = np.zeros(NTR, dtype=np.float32)
test_preds = np.zeros(NTE, dtype=np.float32)

test_dataset = TabularDataset(X_cat_te, X_num_te)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE * 2, shuffle=False, num_workers=2)

print("=" * 80)
print("🚀 Training 5-Fold Stealth Fraud Contrastive Specialist (Focal Loss gamma=3.0)")
print("=" * 80)

for fold, (trn_idx, val_idx) in enumerate(FOLDS):
    t_f0 = time.time()
    trn_ds = TabularDataset(X_cat_tr[trn_idx], X_num_tr[trn_idx], y[trn_idx])
    val_ds = TabularDataset(X_cat_tr[val_idx], X_num_tr[val_idx], y[val_idx])
    
    trn_loader = DataLoader(trn_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE * 2, shuffle=False, num_workers=2, pin_memory=True)
    
    model = StealthResNet(cat_dims, X_num_tr.shape[1], d_model=256, n_blocks=3, dropout=0.15).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    total_steps = len(trn_loader) * EPOCHS
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)
    criterion = BinaryFocalLossWithLogits(alpha=0.75, gamma=3.0)
    scaler = GradScaler()
    
    best_auc = 0.0
    best_val_preds = None
    
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for x_c, x_n, y_b in trn_loader:
            x_c, x_n, y_b = x_c.to(device), x_n.to(device), y_b.to(device)
            optimizer.zero_grad()
            with autocast():
                logits = model(x_c, x_n)
                loss = criterion(logits, y_b)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item() * len(y_b)
            
        # Validation
        model.eval()
        val_logits = []
        with torch.no_grad():
            for x_c, x_n, _ in val_loader:
                x_c, x_n = x_c.to(device), x_n.to(device)
                with autocast():
                    log_b = model(x_c, x_n)
                val_logits.append(log_b.cpu().numpy())
        val_logits = np.concatenate(val_logits)
        val_prob = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -15, 15)))
        auc = roc_auc_score(y[val_idx], val_prob)
        if auc > best_auc:
            best_auc = auc
            best_val_preds = val_prob
            torch.save(model.state_dict(), f"best_model_fold_{fold}.pt")
            
    oof_preds[val_idx] = best_val_preds
    print(f"Fold {fold+1}/5 Best Stealth AUC: {best_auc:.6f} in {time.time()-t_f0:.1f}s")
    
    # Predict on test set
    model.load_state_dict(torch.load(f"best_model_fold_{fold}.pt"))
    model.eval()
    fold_test_logits = []
    with torch.no_grad():
        for x_c, x_n in test_loader:
            x_c, x_n = x_c.to(device), x_n.to(device)
            with autocast():
                t_log = model(x_c, x_n)
            fold_test_logits.append(t_log.cpu().numpy())
    fold_test_logits = np.concatenate(fold_test_logits)
    fold_test_prob = 1.0 / (1.0 + np.exp(-np.clip(fold_test_logits, -15, 15)))
    test_preds += (rankdata(fold_test_prob) / NTE) / 5.0

overall_cv = roc_auc_score(y, oof_preds)
print("=" * 80)
print(f"🏆 Overall 5-Fold Stealth Specialist OOF AUC: {overall_cv:.6f}")
print("=" * 80)
"""))

    # Cell 7: ZALL_6 Calibration & Export
    cells.append(nbf.v4.new_code_cell("""# Step 6: ZALL_6 Zero-Fraud Manifold Calibration and Artifact Export

clean_tr = ((tr["cvv_retry_count"] == 0) & (tr["prior_disputes"] == 0) & 
            (~tr["is_new_merchant"].astype(bool)) & (~tr["is_foreign_transaction"].astype(bool)) & 
            (~tr["used_vpn"].astype(bool)) & (~tr["ip_country_mismatch"].astype(bool)) & 
            (~tr["billing_shipping_mismatch"].astype(bool)) & (~tr["is_ai_generated_scam_attempt"].astype(bool))).to_numpy()

clean_te = ((te["cvv_retry_count"] == 0) & (te["prior_disputes"] == 0) & 
            (~te["is_new_merchant"].astype(bool)) & (~te["is_foreign_transaction"].astype(bool)) & 
            (~te["used_vpn"].astype(bool)) & (~te["ip_country_mismatch"].astype(bool)) & 
            (~te["billing_shipping_mismatch"].astype(bool)) & (~te["is_ai_generated_scam_attempt"].astype(bool))).to_numpy()

def compute_manifold_z6(df, clean_mask):
    z1 = df["merchant_risk_score"].to_numpy() < 13.1
    z2 = (df["velocity_score"].to_numpy() <= 4.1) & (df["merchant_risk_score"].to_numpy() <= 20.0)
    z34 = clean_mask & (((df["velocity_score"].to_numpy() <= 4.1) & (df["merchant_risk_score"].to_numpy() <= 33.8)) |
                        ((df["velocity_score"].to_numpy() <= 6.0) & (df["merchant_risk_score"].to_numpy() <= 25.0)))
    z5 = clean_mask & (df["velocity_score"].to_numpy() <= 5.0) & (df["merchant_risk_score"].to_numpy() <= 35.0) & (df["amount_usd"].to_numpy() <= 30.0)
    z6 = clean_mask & (df["velocity_score"].to_numpy() <= 5.0) & (df["merchant_risk_score"].to_numpy() <= 40.0) & (df["amount_usd"].to_numpy() <= 40.0) & (df["txn_count_last_24h"].to_numpy() <= 1)
    return z1 | z2 | z34 | z5 | z6

manifold_tr = compute_manifold_z6(tr, clean_tr)
manifold_te = compute_manifold_z6(te, clean_te)

print(f"Train ZALL_6 Manifold: {manifold_tr.sum():,} rows ({manifold_tr.mean():.2%}) | Frauds: {y[manifold_tr].sum()}")
print(f"Test ZALL_6 Manifold:  {manifold_te.sum():,} rows ({manifold_te.mean():.2%})")

# Calibrate OOF
fmin_tr = np.min(oof_preds[~manifold_tr])
oof_cal = oof_preds.copy()
oof_cal[manifold_tr] = np.minimum(oof_cal[manifold_tr], fmin_tr - 1e-7)
cv_cal = roc_auc_score(y, oof_cal)
print(f"Calibrated OOF AUC: {cv_cal:.6f} ({(cv_cal - overall_cv)*1e5:+.1f} pts manifold gain)")

# Calibrate Test
fmin_te = np.min(test_preds[~manifold_te])
test_cal = test_preds.copy()
test_cal[manifold_te] = np.minimum(test_cal[manifold_te], fmin_te - 1e-7)
test_final = (rankdata(test_cal) - 0.5) / NTE

# Save Outputs
np.save("oof_stealth_specialist.npy", oof_preds)
np.save("oof_stealth_specialist_cal.npy", oof_cal)
np.save("test_stealth_specialist.npy", test_preds)
np.save("test_stealth_specialist_cal.npy", test_final)

sub = sample_sub.copy()
sub["is_fraud"] = test_final
sub.to_csv("submission.csv", index=False)
print("✅ Success! Predictions and submission.csv exported to /kaggle/working")
"""))

    nb.cells = cells
    out_file = Path("/home/shivamgravity/projects/kaggle/kaggle-pgs/pgs-s6e11/code/exp9_stealth_fraud_specialist/model.ipynb")
    with open(out_file, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Successfully generated notebook: {out_file} ({len(cells)} cells)")

if __name__ == "__main__":
    build_exp9_notebook()
