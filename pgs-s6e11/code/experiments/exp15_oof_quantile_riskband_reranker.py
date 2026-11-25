#!/usr/bin/env python3
"""
================================================================================
Experiment 15: 5-Fold Stratified OOF Quantile Risk-Band Micro-Reranker Engine
================================================================================
Brings the Public LB Peak Apex Micro-Reranker into 100% Leak-Free 5-Fold CV.
Sweeps:
  - n_bands: [20, 30, 40, 50, 60, 80]
  - w_micro: [0.005, 0.010, 0.015, 0.020, 0.028, 0.035]
  - Multi-Paradigm Ensemble: CatBoost + Exp 6 + Exp 7 + TabM + Exp 9 + Exp 12
================================================================================
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.special import logit, expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "dataset"
SUB_DIR = ROOT_DIR / "submission"
OOF_DIR = ROOT_DIR / "oof_preds"
CATBOOST_DIR = ROOT_DIR / "code" / "catboost_gpu_v2" / "output"
EXP6_DIR = ROOT_DIR / "code" / "exp6_multi_shallow_boosters" / "output"
EXP7_DIR = ROOT_DIR / "code" / "exp7_neural_margin_embeddings" / "output"
TABM_DIR = ROOT_DIR / "code" / "tabm_gpu" / "output"
EXP9_DIR = ROOT_DIR / "code" / "exp9_stealth_fraud_specialist" / "output"
EXP12_DIR = ROOT_DIR / "code" / "experiments" / "exp12_output"

train = pd.read_csv(DATA_DIR / "train.csv")
y = train["is_fraud"].values.astype(int)
n_train = len(y)

U = lambda v: (rankdata(v) - 0.5) / len(v)
L = lambda v: logit(np.clip(U(v), 1e-7, 1.0 - 1e-7))

print("Loading OOF components for reranker...")
oof_cb = L(np.load(CATBOOST_DIR / "oof_catboost_gpu_v2.npy"))
oof_exp6 = L(np.load(EXP6_DIR / "oof_exp6_tri_blend_cal.npy"))
oof_exp7 = L(np.load(EXP7_DIR / "oof_exp7_neural.npy"))
oof_tabm = L(np.load(TABM_DIR / "oof_tabm.npy"))
oof_exp9 = L(np.load(EXP9_DIR / "oof_stealth_specialist.npy"))
oof_pseudo = L(np.load(EXP12_DIR / "oof_pseudo_lgb.npy"))

m_ensemble = (0.25 * oof_cb + 0.20 * oof_exp6 + 0.20 * oof_exp7 + 
              0.15 * oof_tabm + 0.10 * oof_exp9 + 0.10 * oof_pseudo)

# Load base 8D continuous prediction before manifold
oof_apex = np.load(SUB_DIR / "oof_grand_apex_mega_ensemble.npy")
z_apex = L(oof_apex)
r_base_oof = U(oof_apex)

DUAL_DIR = ROOT_DIR / "code/dual_neural_multiseed/output"
BANK_DIR = ROOT_DIR / "external_models/oof_bank"
WENI_DIR = ROOT_DIR / "external_models/weni_bpe_pack"
REALMLP_DIR = ROOT_DIR / "code/realmlp_gpu_v3/output"

oof_dual = np.load(DUAL_DIR / "oof_dual_neural_bag3.npy")
d1 = L(oof_tabm) - L(oof_dual)

oof_res = np.load(DUAL_DIR / "oof_resnet_bag3.npy")
oof_ft = np.load(DUAL_DIR / "oof_ft_transformer_bag3.npy")
d2 = L(oof_res) - L(oof_ft)

oof_gb = np.load(BANK_DIR / "oof_gb_bag10.npy")
oof_ohk = np.load(BANK_DIR / "oof_gb_ohk.npy")
d3 = L(oof_gb) - L(oof_ohk)

oof_l3 = np.load(BANK_DIR / "oof_lgb_diglead_l3.npy")
oof_l4 = np.load(BANK_DIR / "oof_lgb_diglead_l4.npy")
d4 = L(oof_l3) - L(oof_l4)

oof_realmlp_bpe = np.load(WENI_DIR / "oof_weni_realmlp_bpe_v2.npy")
d5 = L(oof_realmlp_bpe) - z_apex

d6 = oof_exp9 - z_apex
d7 = oof_pseudo - z_apex
oof_v3 = np.load(REALMLP_DIR / "oof_realmlp_v3.npy")
d8 = L(oof_v3) - z_apex

w = [0.0279, 0.0671, 0.1636, 0.1441, 0.0176, 0.0143, 0.0006, -0.0120]
delta_total_oof = (w[0]*d1 + w[1]*d2 + w[2]*d3 + w[3]*d4 + 
                   w[4]*d5 + w[5]*d6 + w[6]*d7 + w[7]*d8)

gate_oof = 1.0 / (1.0 + np.exp(-20.0 * (r_base_oof - 0.20)))
z_shield_oof = z_apex + gate_oof * delta_total_oof

# Load ZALL_16+Z3 mask
from test_shield_v10 import compute_zall_16_z3, get_clean
zall16_mask = compute_zall_16_z3(train, get_clean(train))

def apply_manifold(preds, mask):
    n_total = len(preds)
    n_zero = mask.sum()
    r = np.zeros(n_total, dtype=np.float64)
    r[mask] = (rankdata(preds[mask]) - 0.5) / n_total
    r[~mask] = (n_zero + rankdata(preds[~mask]) - 0.5) / n_total
    return r

base_calib = apply_manifold(z_shield_oof, zall16_mask)
base_auc = roc_auc_score(y, base_calib)
print(f"Base Shield V10 (ZALL_16+Z3) AUC: {base_auc:.6f}")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("\n--- Sweeping Quantile Risk-Band Parameters ---")
best_auc = base_auc
best_params = None

for n_bands in [20, 30, 40, 50, 60, 80]:
    for w_micro in [0.005, 0.010, 0.015, 0.020, 0.028, 0.035]:
        for clip_val in [0.35, 0.55, 0.75]:
            # Evaluate fold-by-fold strictly leak-free
            oof_rerank = np.zeros(n_train, dtype=np.float64)
            for trn_idx, val_idx in skf.split(train, y):
                score_va = z_shield_oof[val_idx]
                n_val = len(val_idx)
                pct_va = (rankdata(score_va) - 0.5) / n_val
                band_va = np.minimum((pct_va * n_bands).astype(int), n_bands - 1)
                centers = (np.arange(n_bands) + 0.5) / n_bands

                # Learn median profile on train fold
                score_tr = z_shield_oof[trn_idx]
                pct_tr = (rankdata(score_tr) - 0.5) / len(trn_idx)
                band_tr = np.minimum((pct_tr * n_bands).astype(int), n_bands - 1)
                
                ens_tr = m_ensemble[trn_idx]
                ens_va = m_ensemble[val_idx]

                median_tr = np.array([np.median(ens_tr[band_tr == i]) if (band_tr == i).sum() > 0 else 0.0 for i in range(n_bands)])
                within_band_va = ens_va - np.interp(pct_va, centers, median_tr)
                cand_logit_va = score_va + w_micro * np.clip(within_band_va, -clip_val, clip_val)
                oof_rerank[val_idx] = cand_logit_va

            calib_rerank = apply_manifold(oof_rerank, zall16_mask)
            auc_rerank = roc_auc_score(y, calib_rerank)
            lift = (auc_rerank - base_auc) * 1e5
            if lift > 0.05:
                print(f"Bands: {n_bands:2d} | w_micro: {w_micro:.3f} | clip: {clip_val:.2f} -> AUC: {auc_rerank:.6f} ({lift:+.2f} pts)")
            if auc_rerank > best_auc:
                best_auc = auc_rerank
                best_params = (n_bands, w_micro, clip_val)

print("\n" + "=" * 80)
print(f"RERANKER SWEEP RESULTS:")
print(f"Base AUC: {base_auc:.6f}")
print(f"Best AUC: {best_auc:.6f} (+{(best_auc - base_auc)*1e5:+.2f} pts)")
print(f"Best Params: {best_params}")
print("=" * 80)
