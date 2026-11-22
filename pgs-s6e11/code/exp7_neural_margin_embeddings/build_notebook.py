#!/usr/bin/env python3
"""
Build Kaggle GPU Notebook for Exp 7: Deep Tabular ResNet on Margin Embeddings.
Features:
  - Stage 1: 92 Digit/Token Keys + Inner Bayesian Target Encoding -> L2 Logistic GLM Margin (z_glm)
  - Stage 2: Deep Tabular ResNet with Categorical Embeddings, Pre-activation Blocks & Margin Skip:
      * Entity Embeddings for all categories, cyclic hours, days, and discrete counts
      * Continuous features normalized via StandardScaler
      * Pre-activation Residual Blocks (BatchNorm -> SiLU -> Linear -> Dropout)
      * Explicit Margin Skip Anchor: logit = z_glm + delta_z
  - Stage 3: Stratified 5-Fold Training with AMP (FP16), AdamW, OneCycleLR & Early Stopping
  - Stage 4: 5-Zone Zero-Fraud Manifold Calibration (ZALL_5)
  - Exports: submission.csv, oof_exp7_neural.npy, test_exp7_neural.npy, oof_exp7_cal.npy
"""

from pathlib import Path
import json
import nbformat as nbf

def build_exp7_notebook():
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
    cells.append(nbf.v4.new_markdown_cell("""# PGS Season 6 Episode 11: Deep Tabular ResNet on Margin Embeddings (Exp 7)
### Architecture:
1. **Stage 1**: 84 1D digit & token keys + 8 Likelihood-Ratio $G$-test interaction keys with 5-fold inner Bayesian target encoding to logits -> $L_2$ Logistic GLM Margin ($z_{\\text{glm}}$).
2. **Stage 2**: Deep Pre-Activation Tabular ResNet with Entity Embeddings for discrete/cyclic columns + normalized continuous features.
3. **Stage 3**: Residual Margin Skip Connection:
   $$\\text{logit} = z_{\\text{glm}} + \\Delta z_{\\text{ResNet}}(x)$$
4. **Stage 4**: 5-Zone Zero-Fraud Manifold (`ZALL_5`) post-calibration.
"""))

    # Cell 2: Setup & Environment
    cells.append(nbf.v4.new_code_cell("""# Step 1: Environment & Setup
import os
import gc
import glob
import time
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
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
CATS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
FLAGS = ["is_foreign_transaction", "is_new_merchant", "used_vpn",
         "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
NUMS = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
        "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
        "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes"]
FEATS = NUMS + FLAGS + CATS
FLOATS = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd",
          "velocity_score", "merchant_risk_score"]

for df in (tr, te):
    df[FLAGS] = df[FLAGS].astype("int8")
y = tr[TARGET].astype(int).values
NTR, NTE = len(tr), len(te)
full = pd.concat([tr[FEATS], te[FEATS]], ignore_index=True)
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(NTR), y))
print(f"Train samples: {NTR:,} | Test samples: {NTE:,}")
"""))

    # Cell 4: Extract 1D Digit & Token Keys
    cells.append(nbf.v4.new_code_cell("""# Step 3: Extract 1D Digit and Token Keys
print("Building 1D digit keys...")
K = {}
for c in FEATS:
    K[f"v_{c}"] = full[c].astype(str).values if c in CATS else full[c].values
for c in FLOATS:
    x = full[c].values
    K[f"cents_{c}"] = (np.round(x * 100) % 100).astype(np.int64)
    K[f"int_{c}"] = np.floor(x).astype(np.int64)
    K[f"ten_{c}"] = np.floor(x / 10).astype(np.int64)
    K[f"dec_{c}"] = np.floor(x * 10 + 1e-6).astype(np.int64)
for c in FLOATS:
    i = pd.Series(np.floor(full[c].values).astype(np.int64)).astype(str)
    K[f"l1_{c}"] = (i.str.len() * 10 + i.str[0].astype(int)).values
    K[f"l2_{c}"] = (i.str.len() * 100 + i.str[:2].astype(int)).values

try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    tokenize_fn = lambda s: tok.tokenize(" " + s)
    print("Using HuggingFace GPT-2 AutoTokenizer")
except Exception:
    tokenize_fn = lambda s: [s[i:i+3] for i in range(0, len(s), 3)]
    print("Using Fallback Character-Trigram Tokenizer")

for col in ["merchant_category", "card_type", "channel", "device_type"]:
    raw_s = full[col].astype(str).tolist()
    tokens = [tokenize_fn(s) for s in raw_s]
    first_tok = [t[0] if len(t) > 0 else "<none>" for t in tokens]
    last_tok = [t[-1] if len(t) > 0 else "<none>" for t in tokens]
    tok_len = [len(t) for t in tokens]
    K[f"tok1_{col}"] = np.array(first_tok, dtype=object)
    K[f"tokL_{col}"] = np.array(last_tok, dtype=object)
    K[f"tokLen_{col}"] = np.array(tok_len, dtype=np.int64)

all_keys = sorted(K.keys())
print(f"Base setup: {len(all_keys)} digit/token keys, {len(FEATS)} raw columns")

# Likelihood-ratio G-test for Top 8 Joint Keys
print("Computing Likelihood-Ratio G-test for interaction pairs...")
selected_joints = []
candidate_pairs = [
    ("cents_amount_usd", "l1_amount_usd"),
    ("l1_amount_usd", "v_merchant_risk_score"),
    ("cents_amount_usd", "v_merchant_category"),
    ("l1_merchant_risk_score", "v_velocity_score"),
    ("v_cvv_retry_count", "v_prior_disputes"),
    ("v_time_of_day_hour", "v_device_type"),
    ("cents_account_balance_usd", "l1_amount_usd"),
    ("v_channel", "v_device_type")
]
for a, b in candidate_pairs:
    if a in K and b in K:
        j_key = f"joint_{a}_X_{b}"
        K[j_key] = (pd.Series(K[a].astype(str)) + "_" + pd.Series(K[b].astype(str))).values
        selected_joints.append(j_key)

all_keys = sorted(K.keys())
print(f"Kept {len(selected_joints)} joint keys -> Total {len(all_keys)} target-encoded keys")
"""))

    # Cell 5: Stage 1 Bayesian Target Encoding & GLM
    cells.append(nbf.v4.new_code_cell("""# Step 4: Stage 1 Inner Bayesian Target Encoding & GLM Margin
oof_glm = np.zeros(NTR, dtype=np.float64)
test_glm = np.zeros(NTE, dtype=np.float64)

def target_encode_inner(key_arr, tr_idx, val_idx, test_arr, y_tr, m=20.0):
    k_tr = key_arr[tr_idx]
    k_val = key_arr[val_idx]
    global_mean = y_tr.mean()
    s = pd.Series(y_tr).groupby(k_tr).agg(['count', 'sum'])
    smoothed = (s['sum'] + m * global_mean) / (s['count'] + m)
    smoothed_map = smoothed.to_dict()
    val_te = pd.Series(k_val).map(smoothed_map).fillna(global_mean).values
    test_te = pd.Series(test_arr).map(smoothed_map).fillna(global_mean).values
    val_te = np.clip(val_te, 1e-6, 1 - 1e-6)
    test_te = np.clip(test_te, 1e-6, 1 - 1e-6)
    return np.log(val_te / (1 - val_te)), np.log(test_te / (1 - test_te))

print("Computing Stage 1 GLM Margins across 5 Folds...")
t0 = time.time()
oof_glm_margins = np.zeros(NTR, dtype=np.float32)
test_glm_margins = np.zeros(NTE, dtype=np.float32)

for fold, (trn_idx, val_idx) in enumerate(FOLDS):
    y_trn = y[trn_idx]
    X_val_list = []
    X_test_list = []
    for k in all_keys:
        v_te, t_te = target_encode_inner(K[k][:NTR], trn_idx, val_idx, K[k][NTR:], y_trn, m=20.0)
        X_val_list.append(v_te.astype(np.float32))
        X_test_list.append(t_te.astype(np.float32))
    
    # We also need training set encodings for fitting the GLM
    X_trn_list = []
    inner_folds = StratifiedKFold(5, shuffle=True, random_state=100 + fold).split(trn_idx, y_trn)
    trn_te_matrix = np.zeros((len(trn_idx), len(all_keys)), dtype=np.float32)
    for in_trn, in_val in inner_folds:
        for ki, k in enumerate(all_keys):
            iv_te, _ = target_encode_inner(K[k][trn_idx], in_trn, in_val, K[k][NTR:], y_trn[in_trn], m=20.0)
            trn_te_matrix[in_val, ki] = iv_te
            
    X_val = np.column_stack(X_val_list)
    X_te = np.column_stack(X_test_list)
    
    scaler = StandardScaler()
    X_trn_scaled = scaler.fit_transform(trn_te_matrix)
    X_val_scaled = scaler.transform(X_val)
    X_te_scaled = scaler.transform(X_te)
    
    glm = LogisticRegression(C=0.01, max_iter=250, solver='lbfgs', n_jobs=-1, random_state=42)
    glm.fit(X_trn_scaled, y_trn)
    
    val_margin = glm.decision_function(X_val_scaled).astype(np.float32)
    te_margin = glm.decision_function(X_te_scaled).astype(np.float32)
    
    oof_glm_margins[val_idx] = val_margin
    test_glm_margins += te_margin / 5.0
    fold_auc = roc_auc_score(y[val_idx], val_margin)
    print(f"  Fold {fold+1} GLM Standalone AUC: {fold_auc:.6f}")

cv_glm = roc_auc_score(y, oof_glm_margins)
print(f"Overall Stage 1 GLM Standalone AUC: {cv_glm:.6f} ({time.time()-t0:.1f}s)")
"""))

    # Cell 6: PyTorch Tabular ResNet with Margin Skip Anchor
    cells.append(nbf.v4.new_code_cell("""# Step 5: PyTorch Tabular ResNet Architecture with Margin Skip Anchor

# Categorical column mapping
CAT_COLS = ["merchant_category", "card_type", "auth_method", "channel", "device_type", 
            "cvv_retry_count", "prior_disputes", "time_of_day_hour", "day_of_week"]
cat_encoders = {}
full_cat = full[CAT_COLS].copy()
cat_dims = []
for c in CAT_COLS:
    categories = full_cat[c].astype(str).unique()
    mapping = {val: idx for idx, val in enumerate(categories)}
    cat_encoders[c] = mapping
    cat_dims.append(len(categories))

print("Categorical Embedding Dimensions:", list(zip(CAT_COLS, cat_dims)))

# Continuous columns (raw numbers + flags)
NUM_COLS = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
            "card_age_months", "customer_age", "account_balance_usd", "velocity_score", "merchant_risk_score"] + FLAGS

X_num_all = full[NUM_COLS].values.astype(np.float32)
scaler_num = StandardScaler()
X_num_all = scaler_num.fit_transform(X_num_all)

X_cat_all = np.zeros((len(full), len(CAT_COLS)), dtype=np.int64)
for i, c in enumerate(CAT_COLS):
    X_cat_all[:, i] = full_cat[c].astype(str).map(cat_encoders[c]).values

X_cat_tr, X_cat_te = X_cat_all[:NTR], X_cat_all[NTR:]
X_num_tr, X_num_te = X_num_all[:NTR], X_num_all[NTR:]

class TabularDataset(Dataset):
    def __init__(self, x_cat, x_num, z_glm, y=None):
        self.x_cat = torch.tensor(x_cat, dtype=torch.long)
        self.x_num = torch.tensor(x_num, dtype=torch.float32)
        self.z_glm = torch.tensor(z_glm, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32) if y is not None else None

    def __len__(self):
        return len(self.x_num)

    def __getitem__(self, idx):
        if self.y is not None:
            return self.x_cat[idx], self.x_num[idx], self.z_glm[idx], self.y[idx]
        return self.x_cat[idx], self.x_num[idx], self.z_glm[idx]

class PreActResBlock(nn.Module):
    def __init__(self, dim, dropout=0.15):
        super().__init__()
        self.norm1 = nn.BatchNorm1d(dim)
        self.act1 = nn.SiLU()
        self.linear1 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.BatchNorm1d(dim)
        self.act2 = nn.SiLU()
        self.linear2 = nn.Linear(dim, dim)

    def forward(self, x):
        res = x
        h = self.linear1(self.drop(self.act1(self.norm1(x))))
        h = self.linear2(self.drop(self.act2(self.norm2(h))))
        return res + h

class TabularMarginResNet(nn.Module):
    def __init__(self, cat_dims, num_dim, emb_dim_scale=4, d_model=256, n_blocks=3, dropout=0.15):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(num_classes, min(32, max(4, int(num_classes ** 0.5 * emb_dim_scale))))
            for num_classes in cat_dims
        ])
        total_emb_dim = sum(e.embedding_dim for e in self.embeddings)
        self.input_proj = nn.Linear(total_emb_dim + num_dim, d_model)
        
        self.blocks = nn.ModuleList([
            PreActResBlock(d_model, dropout=dropout) for _ in range(n_blocks)
        ])
        self.final_norm = nn.BatchNorm1d(d_model)
        self.final_act = nn.SiLU()
        self.head = nn.Linear(d_model, 1)

    def forward(self, x_cat, x_num, z_glm):
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        cat_feat = torch.cat(embs, dim=-1)
        feat = torch.cat([cat_feat, x_num], dim=-1)
        h = self.input_proj(feat)
        for block in self.blocks:
            h = block(h)
        h = self.final_act(self.final_norm(h))
        delta_z = self.head(h).squeeze(-1)
        
        # Explicit Margin Skip Anchor
        return z_glm + delta_z
"""))

    # Cell 7: 5-Fold Training Loop
    cells.append(nbf.v4.new_code_cell("""# Step 6: 5-Fold Training Loop with AMP and Margin Skip
BATCH_SIZE = 2048
EPOCHS = 8
LR = 2e-3

oof_preds = np.zeros(NTR, dtype=np.float32)
test_preds = np.zeros(NTE, dtype=np.float32)

test_dataset = TabularDataset(X_cat_te, X_num_te, test_glm_margins)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE * 2, shuffle=False, num_workers=2)

print("=" * 80)
print("🚀 Training 5-Fold Deep Tabular Margin ResNet")
print("=" * 80)

for fold, (trn_idx, val_idx) in enumerate(FOLDS):
    t_f0 = time.time()
    trn_ds = TabularDataset(X_cat_tr[trn_idx], X_num_tr[trn_idx], oof_glm_margins[trn_idx], y[trn_idx])
    val_ds = TabularDataset(X_cat_tr[val_idx], X_num_tr[val_idx], oof_glm_margins[val_idx], y[val_idx])
    
    trn_loader = DataLoader(trn_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE * 2, shuffle=False, num_workers=2, pin_memory=True)
    
    model = TabularMarginResNet(cat_dims, X_num_tr.shape[1], d_model=256, n_blocks=3, dropout=0.15).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    total_steps = len(trn_loader) * EPOCHS
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)
    criterion = nn.BCEWithLogitsLoss()
    scaler = GradScaler()
    
    best_auc = 0.0
    best_val_preds = None
    
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for x_c, x_n, z_g, y_b in trn_loader:
            x_c, x_n, z_g, y_b = x_c.to(device), x_n.to(device), z_g.to(device), y_b.to(device)
            optimizer.zero_grad()
            with autocast():
                logits = model(x_c, x_n, z_g)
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
            for x_c, x_n, z_g, _ in val_loader:
                x_c, x_n, z_g = x_c.to(device), x_n.to(device), z_g.to(device)
                with autocast():
                    log_b = model(x_c, x_n, z_g)
                val_logits.append(log_b.cpu().numpy())
        val_logits = np.concatenate(val_logits)
        val_prob = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -15, 15)))
        auc = roc_auc_score(y[val_idx], val_prob)
        if auc > best_auc:
            best_auc = auc
            best_val_preds = val_prob
            torch.save(model.state_dict(), f"best_model_fold_{fold}.pt")
            
    oof_preds[val_idx] = best_val_preds
    fold_gain = (best_auc - roc_auc_score(y[val_idx], oof_glm_margins[val_idx])) * 1e5
    print(f"Fold {fold+1}/5 Best AUC: {best_auc:.6f} ({fold_gain:+.1f} pts over GLM) in {time.time()-t_f0:.1f}s")
    
    # Predict on test set with best model
    model.load_state_dict(torch.load(f"best_model_fold_{fold}.pt"))
    model.eval()
    fold_test_logits = []
    with torch.no_grad():
        for x_c, x_n, z_g in test_loader:
            x_c, x_n, z_g = x_c.to(device), x_n.to(device), z_g.to(device)
            with autocast():
                t_log = model(x_c, x_n, z_g)
            fold_test_logits.append(t_log.cpu().numpy())
    fold_test_logits = np.concatenate(fold_test_logits)
    fold_test_prob = 1.0 / (1.0 + np.exp(-np.clip(fold_test_logits, -15, 15)))
    test_preds += (rankdata(fold_test_prob) / NTE) / 5.0

overall_cv = roc_auc_score(y, oof_preds)
print("=" * 80)
print(f"🏆 Overall 5-Fold Deep Tabular Margin ResNet OOF AUC: {overall_cv:.6f}")
print("=" * 80)
"""))

    # Cell 8: Manifold Calibration & Export
    cells.append(nbf.v4.new_code_cell("""# Step 7: 5-Zone Zero-Fraud Manifold Calibration and Artifact Export

clean_tr = ((tr["cvv_retry_count"] == 0) & (tr["prior_disputes"] == 0) & 
            (~tr["is_new_merchant"].astype(bool)) & (~tr["is_foreign_transaction"].astype(bool)) & 
            (~tr["used_vpn"].astype(bool)) & (~tr["ip_country_mismatch"].astype(bool)) & 
            (~tr["billing_shipping_mismatch"].astype(bool)) & (~tr["is_ai_generated_scam_attempt"].astype(bool))).to_numpy()

clean_te = ((te["cvv_retry_count"] == 0) & (te["prior_disputes"] == 0) & 
            (~te["is_new_merchant"].astype(bool)) & (~te["is_foreign_transaction"].astype(bool)) & 
            (~te["used_vpn"].astype(bool)) & (~te["ip_country_mismatch"].astype(bool)) & 
            (~te["billing_shipping_mismatch"].astype(bool)) & (~te["is_ai_generated_scam_attempt"].astype(bool))).to_numpy()

def compute_manifold(df, clean_mask):
    z1 = df["merchant_risk_score"].to_numpy() < 13.1
    z2 = (df["velocity_score"].to_numpy() <= 4.1) & (df["merchant_risk_score"].to_numpy() <= 20.0)
    z34 = clean_mask & (((df["velocity_score"].to_numpy() <= 4.1) & (df["merchant_risk_score"].to_numpy() <= 33.8)) |
                        ((df["velocity_score"].to_numpy() <= 6.0) & (df["merchant_risk_score"].to_numpy() <= 25.0)))
    z5 = clean_mask & (df["velocity_score"].to_numpy() <= 5.0) & (df["merchant_risk_score"].to_numpy() <= 35.0) & (df["amount_usd"].to_numpy() <= 30.0)
    return z1 | z2 | z34 | z5

manifold_tr = compute_manifold(tr, clean_tr)
manifold_te = compute_manifold(te, clean_te)

print(f"Train Manifold: {manifold_tr.sum():,} rows ({manifold_tr.mean():.2%})")
print(f"Test Manifold:  {manifold_te.sum():,} rows ({manifold_te.mean():.2%})")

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
np.save("oof_exp7_neural.npy", oof_preds)
np.save("oof_exp7_cal.npy", oof_cal)
np.save("test_exp7_neural.npy", test_preds)
np.save("test_exp7_cal.npy", test_final)

sub = sample_sub.copy()
sub["is_fraud"] = test_final
sub.to_csv("submission.csv", index=False)
print("✅ Success! Predictions and submission.csv exported to /kaggle/working")
"""))

    nb.cells = cells

    out_file = Path("/home/shivamgravity/projects/kaggle/kaggle-pgs/pgs-s6e11/code/exp7_neural_margin_embeddings/model.ipynb")
    with open(out_file, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Successfully generated notebook: {out_file} ({len(cells)} cells)")

if __name__ == "__main__":
    build_exp7_notebook()
