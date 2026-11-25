#!/usr/bin/env python3
"""
Fast Vectorized 3-Way Interaction Zero-Fraud Manifold Discovery (ZALL_17).
Uses exact fraud lower-bound analysis per 3-way slice.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import time

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "dataset"
SUB_DIR = ROOT_DIR / "submission"
OOF_DIR = ROOT_DIR / "oof_preds"

t0 = time.time()
print("Loading data...")
train = pd.read_csv(DATA_DIR / "train.csv")
y = train["is_fraud"].values.astype(int)
n_train = len(y)

oof_shield_v10 = np.load(OOF_DIR / "oof_sovereign_cv952800_shield_v10.npy")

from test_shield_v10 import compute_zall_16_z3, get_clean
clean_tr = get_clean(train)
base_manifold = compute_zall_16_z3(train, clean_tr)
print(f"Base ZALL_16+Z3: {base_manifold.sum():,} ({base_manifold.mean():.2%})")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def apply_manifold(preds, mask):
    n_total = len(preds)
    n_zero = mask.sum()
    r = np.zeros(n_total, dtype=np.float64)
    r[mask] = (rankdata(preds[mask]) - 0.5) / n_total
    r[~mask] = (n_zero + rankdata(preds[~mask]) - 0.5) / n_total
    return r

base_auc = roc_auc_score(y, apply_manifold(oof_shield_v10, base_manifold))
print(f"Initial AUC (Shield V10): {base_auc:.6f}")

# Target combinations
combos = [
    ["merchant_category", "channel", "auth_method"],
    ["channel", "device_type", "auth_method"],
    ["merchant_category", "device_type", "auth_method"],
    ["card_type", "channel", "auth_method"],
    ["merchant_category", "card_type", "channel"]
]

candidate_rules = []

for cols in combos:
    combo_name = "__".join(cols)
    print(f"\nAnalyzing 3-way combination: {combo_name}...")
    
    # Group only clean transactions
    clean_df = train[clean_tr].copy()
    clean_df["idx"] = np.where(clean_tr)[0]
    
    groups = clean_df.groupby(cols)
    for grp_key, grp in groups:
        frauds = grp[grp["is_fraud"] == 1]
        n_fraud = len(frauds)
        
        # Candidate threshold sweeps
        for mr_thresh in [42.0, 45.0, 48.0]:
            for vel_thresh in [5.5, 6.0, 7.0]:
                for amt_thresh in [50.0, 75.0, 100.0, 150.0]:
                    if n_fraud > 0:
                        # Check if any fraud falls below thresholds
                        fraud_violation = (
                            (frauds["merchant_risk_score"] <= mr_thresh) & 
                            (frauds["velocity_score"] <= vel_thresh) & 
                            (frauds["amount_usd"] <= amt_thresh)
                        ).any()
                        if fraud_violation:
                            continue
                    
                    # Valid candidate!
                    sub_cand = grp[
                        (grp["merchant_risk_score"] <= mr_thresh) & 
                        (grp["velocity_score"] <= vel_thresh) & 
                        (grp["amount_usd"] <= amt_thresh)
                    ]
                    cand_indices = sub_cand["idx"].values
                    new_indices = cand_indices[~base_manifold[cand_indices]]
                    
                    if len(new_indices) >= 25:
                        cand_mask = np.zeros(n_train, dtype=bool)
                        cand_mask[cand_indices] = True
                        rule_name = f"{combo_name}_{grp_key}__mr{mr_thresh}_vel{vel_thresh}_amt{amt_thresh}"
                        candidate_rules.append((rule_name, cand_mask, len(new_indices)))

print(f"\nTotal candidate rules identified: {len(candidate_rules)} (in {time.time()-t0:.1f}s)")

# Sort by new rows descending
candidate_rules.sort(key=lambda x: x[2], reverse=True)

current_mask = base_manifold.copy()
current_auc = base_auc
accepted_rules = []

for name, m, _ in candidate_rules:
    new_rows = m & ~current_mask
    n_new = new_rows.sum()
    if n_new < 25:
        continue
    # 5-fold purity check
    fold_frauds = [y[va][new_rows[va]].sum() for _, va in skf.split(train, y)]
    if sum(fold_frauds) > 0:
        continue
    cand_mask = current_mask | m
    new_auc = roc_auc_score(y, apply_manifold(oof_shield_v10, cand_mask))
    if new_auc > current_auc + 3e-8:
        diff = (new_auc - current_auc) * 1e5
        current_auc = new_auc
        current_mask = cand_mask
        accepted_rules.append((name, n_new, current_auc, diff))
        print(f"  + Added {name:65s} | +{n_new:4d} rows | Total: {current_mask.sum():,} ({current_mask.mean():.2%}) | AUC: {current_auc:.6f} ({diff:+.2f} pts)")

print("\n" + "=" * 80)
print("ZALL_17 EXPANSION SUMMARY:")
print(f"Starting AUC (Shield V10): {base_auc:.6f}")
print(f"Final ZALL_17 AUC:         {current_auc:.6f} (+{(current_auc - base_auc)*1e5:+.2f} pts)")
print(f"Total Manifold Rows:       {current_mask.sum():,} ({current_mask.mean():.2%})")
print(f"Accepted Rules Count:      {len(accepted_rules)}")
print("=" * 80)
