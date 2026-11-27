#!/usr/bin/env python3
"""
Test Leak-Free 5-Fold Quantile Risk-Band Reranker on top of Shield V16 (CV 0.953059).
Tests:
  - Multi-paradigm ensemble micro-adjustments within quantile bands.
  - Leak-free fold fitting (computing band medians strictly on train folds).
  - Evaluates both pooled and mean fold CV under ZALL_20 manifold.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.special import logit
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "dataset"
OOF_DIR = ROOT_DIR / "oof_preds"
EXP_DIR = ROOT_DIR / "code/experiments"
CATBOOST_DIR = ROOT_DIR / "code/catboost_gpu_v2/output"
EXP6_DIR = ROOT_DIR / "code/exp6_multi_shallow_boosters/output"
EXP7_DIR = ROOT_DIR / "code/exp7_neural_margin_embeddings/output"
TABM_DIR = ROOT_DIR / "code/tabm_gpu/output"
TABM_V3_DIR = ROOT_DIR / "code/tabm_gpu_v3/output"
EXP9_DIR = ROOT_DIR / "code/exp9_stealth_fraud_specialist/output"
EXP12_DIR = ROOT_DIR / "code/experiments/exp12_output"
BIZZI_DIR = ROOT_DIR / "external_models/bizziberri"

train = pd.read_csv(DATA_DIR / "train.csv")
y = train["is_fraud"].values.astype(int)
n_train = len(y)

# Load Shield V16 OOF
oof_shield_v16 = np.load(OOF_DIR / "oof_sovereign_cv953059_shield_v16.npy")
zall20_mask = np.load(EXP_DIR / "zall_20_train_mask.npy")

def apply_manifold(preds, mask):
    n_total = len(preds)
    n_zero = mask.sum()
    r = np.zeros(n_total, dtype=np.float64)
    r[mask] = (rankdata(preds[mask]) - 0.5) / n_total
    r[~mask] = (n_zero + rankdata(preds[~mask]) - 0.5) / n_total
    return r

base_auc = roc_auc_score(y, oof_shield_v16)
print(f"Base Shield V16 OOF AUC: {base_auc:.6f}")

U = lambda v: (rankdata(v) - 0.5) / len(v)
L = lambda v: logit(np.clip(U(v), 1e-7, 1.0 - 1e-7))

oof_cb = L(np.load(CATBOOST_DIR / "oof_catboost_gpu_v2.npy"))
oof_exp6 = L(np.load(EXP6_DIR / "oof_exp6_tri_blend_cal.npy"))
oof_exp7 = L(np.load(EXP7_DIR / "oof_exp7_neural.npy"))
oof_tabm = L(np.load(TABM_DIR / "oof_tabm.npy"))
oof_exp9 = L(np.load(EXP9_DIR / "oof_stealth_specialist.npy"))
oof_pseudo = L(np.load(EXP12_DIR / "oof_pseudo_lgb.npy"))

yk_df = pd.read_csv(ROOT_DIR / "external_models/yekenot_tabm_pytabkit/oof_preds.csv")
oof_yk = L(yk_df["is_fraud"].values)

b_df = pd.read_csv(BIZZI_DIR / "oof.csv")
oof_bizzi_lgb4 = L(b_df["lgb4"].values)
oof_bizzi_xgb2 = L(b_df["xgb2"].values)

oof_shield_l = L(oof_shield_v16)

# Expanded 9-Paradigm Micro-Reranker Ensemble
m_ensemble = (0.18 * oof_cb + 0.14 * oof_exp6 + 0.14 * oof_exp7 + 
              0.12 * oof_tabm + 0.08 * oof_exp9 + 0.08 * oof_pseudo + 
              0.10 * oof_yk + 0.08 * oof_bizzi_lgb4 + 0.08 * oof_shield_l)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
z_base = oof_shield_l

print("\n--- Sweeping Quantile Risk-Band Parameters on Shield V16 ---")
best_auc = base_auc
best_params = None

for n_bands in [25, 35, 45, 60]:
    for w_micro in [0.001, 0.003, 0.006, 0.010, 0.015]:
        for clip_val in [0.25, 0.40]:
            oof_rerank = np.zeros(n_train, dtype=np.float64)
            for trn_idx, val_idx in skf.split(train, y):
                score_va = z_base[val_idx]
                n_val = len(val_idx)
                pct_va = (rankdata(score_va) - 0.5) / n_val
                band_va = np.minimum((pct_va * n_bands).astype(int), n_bands - 1)
                centers = (np.arange(n_bands) + 0.5) / n_bands

                score_tr = z_base[trn_idx]
                pct_tr = (rankdata(score_tr) - 0.5) / len(trn_idx)
                band_tr = np.minimum((pct_tr * n_bands).astype(int), n_bands - 1)
                
                ens_tr = m_ensemble[trn_idx]
                ens_va = m_ensemble[val_idx]

                median_tr = np.array([np.median(ens_tr[band_tr == i]) if (band_tr == i).sum() > 0 else 0.0 for i in range(n_bands)])
                within_band_va = ens_va - np.interp(pct_va, centers, median_tr)
                cand_logit_va = score_va + w_micro * np.clip(within_band_va, -clip_val, clip_val)
                oof_rerank[val_idx] = cand_logit_va

            calib_rerank = apply_manifold(oof_rerank, zall20_mask)
            auc_rerank = roc_auc_score(y, calib_rerank)
            lift = (auc_rerank - base_auc) * 1e5
            if lift > 0.01:
                fold_aucs = [roc_auc_score(y[va], calib_rerank[va]) for _, va in skf.split(train, y)]
                print(f"Bands: {n_bands:2d} | w_micro: {w_micro:.4f} | clip: {clip_val:.2f} -> AUC: {auc_rerank:.6f} ({lift:+.2f} pts) | Mean Fold: {np.mean(fold_aucs):.6f}")
            if auc_rerank > best_auc:
                best_auc = auc_rerank
                best_params = (n_bands, w_micro, clip_val)

print("\n" + "=" * 80)
print(f"RERANKER ON V16 RESULTS:")
print(f"Base AUC: {base_auc:.6f}")
print(f"Best AUC: {best_auc:.6f} (+{(best_auc - base_auc)*1e5:+.2f} pts)")
print(f"Best Params: {best_params}")
print("=" * 80)
