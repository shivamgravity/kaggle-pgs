#!/usr/bin/env python3
"""
Continuous 10-Dimensional Directional Engine Optimizer under ZALL_18+Z3 (Shield V13).
Optimizes 10 architectural vectors and sigmoid gating parameters:
  d1  : TabM 16-Head GPU Delta (TabM - Dual Neural)
  d2  : PyTorch Tabular ResNet Entity-Embedding Delta (ResNet - FT-Transformer)
  d3  : 10-Bag GBDT Tree Diversity Delta (GB Bag10 - GB OHK)
  d4  : Shallow Tree L3 Regularization Delta (L3 - L4)
  d5  : RealMLP BPE V2 Tokenized Neural Delta (BPE V2 - Apex)
  d6  : Exp 9 Stealth Fraud Specialist (Focal Loss) Delta
  d7  : Exp 12 Semi-Supervised Pseudo Booster Delta
  d8  : RealMLP GPU V3 First-Party Delta
  d9  : Exp 14 Battleground Residual Specialist Delta
  d10 : CatBoost GPU V2 High-Order Interaction Delta (CatBoost - Apex)

Evaluated under asymmetric rare-event power scaling (alpha = 3.5),
continuous sigmoid gating: g(r) = 1 / (1 + exp(-k * (r - r0))),
and the verified ZALL_18+Z3 zero-fraud manifold (74,350 accounts).
"""

import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "dataset"
SUB_DIR = ROOT_DIR / "submission"
OOF_DIR = ROOT_DIR / "oof_preds"
EXP_DIR = ROOT_DIR / "code/experiments"
RULES_JSON_V17 = EXP_DIR / "zall_17_rules.json"
RULES_JSON_V18 = EXP_DIR / "zall_18_rules.json"

EXP9_DIR = ROOT_DIR / "code/exp9_stealth_fraud_specialist/output"
EXP12_DIR = ROOT_DIR / "code/experiments/exp12_output"
EXP14_DIR = ROOT_DIR / "code/experiments/exp14_output"
WENI_DIR = ROOT_DIR / "external_models/weni_bpe_pack"
DUAL_DIR = ROOT_DIR / "code/dual_neural_multiseed/output"
TABM_DIR = ROOT_DIR / "code/tabm_gpu/output"
BANK_DIR = ROOT_DIR / "external_models/oof_bank"
REALMLP_DIR = ROOT_DIR / "code/realmlp_gpu_v3/output"
CATBOOST_DIR = ROOT_DIR / "code/catboost_gpu_v2/output"

ALPHA = 3.5

def rl_asym(v: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    r = (rankdata(v) - 0.5) / len(v)
    r_scaled = r ** alpha
    r_scaled = np.clip(r_scaled, 1e-7, 1.0 - 1e-7)
    return np.log(r_scaled / (1.0 - r_scaled))

def get_clean(df):
    return ((df['cvv_retry_count'] == 0) & (df['prior_disputes'] == 0) & 
            (~df['is_new_merchant'].astype(bool)) & (~df['is_foreign_transaction'].astype(bool)) & 
            (~df['used_vpn'].astype(bool)) & (~df['ip_country_mismatch'].astype(bool)) & 
            (~df['billing_shipping_mismatch'].astype(bool)) & (~df['is_ai_generated_scam_attempt'].astype(bool))).to_numpy()

import sys
sys.path.append(str(EXP_DIR))
from test_shield_v10 import compute_zall_16_z3

def compute_zall_18_z3(df, clean):
    mask = compute_zall_16_z3(df, clean)
    mr_arr = df['merchant_risk_score'].to_numpy()
    vel_arr = df['velocity_score'].to_numpy()
    amt_arr = df['amount_usd'].to_numpy()
    
    with open(RULES_JSON_V17, "r") as f:
        rules_v17 = json.load(f)
    for r in rules_v17:
        c0, c1, c2 = r["cols"]
        v0, v1, v2 = r["vals"]
        mask |= (clean & 
                 (df[c0].to_numpy() == v0) & 
                 (df[c1].to_numpy() == v1) & 
                 (df[c2].to_numpy() == v2) & 
                 (mr_arr <= r["mr"]) & 
                 (vel_arr <= r["vel"]) & 
                 (amt_arr <= r["amt"]))
                 
    with open(RULES_JSON_V18, "r") as f:
        rules_v18 = json.load(f)
    for r in rules_v18:
        c0, c1, c2, c3 = r["cols"]
        v0, v1, v2, v3 = r["vals"]
        mask |= (clean & 
                 (df[c0].to_numpy() == v0) & 
                 (df[c1].to_numpy() == v1) & 
                 (df[c2].to_numpy() == v2) & 
                 (df[c3].to_numpy() == v3) & 
                 (mr_arr <= r["mr"]) & 
                 (vel_arr <= r["vel"]) & 
                 (amt_arr <= r["amt"]))
    return mask

def apply_manifold(preds, mask):
    n_total = len(preds)
    n_zero = mask.sum()
    r = np.zeros(n_total, dtype=np.float64)
    r[mask] = (rankdata(preds[mask]) - 0.5) / n_total
    r[~mask] = (n_zero + rankdata(preds[~mask]) - 0.5) / n_total
    return r

t0 = time.time()
print("=" * 80)
print("🚀 LAUNCHING 10D CONTINUOUS SHIELD V13 ENGINE OPTIMIZER")
print("=" * 80)

print("Loading dataset and OOF components...")
train = pd.read_csv(DATA_DIR / "train.csv")
y = train["is_fraud"].values.astype(int)
n_train = len(y)

clean_tr = get_clean(train)
zall_mask = compute_zall_18_z3(train, clean_tr)
print(f"ZALL_18+Z3 Manifold Active: {zall_mask.sum():,} ({zall_mask.mean():.2%}) | Frauds: {y[zall_mask].sum()}")

# 1. Base Apex
oof_apex = np.load(SUB_DIR / "oof_grand_apex_mega_ensemble.npy")
z_apex = rl_asym(oof_apex)
r_base_oof = (rankdata(oof_apex) - 0.5) / len(oof_apex)

# 2. 10 Architectural Vectors
print("Preparing 10 directional vectors in asymmetric rank space...")
oof_tabm = np.load(TABM_DIR / "oof_tabm.npy")
oof_dual = np.load(DUAL_DIR / "oof_dual_neural_bag3.npy")
d1 = rl_asym(oof_tabm) - rl_asym(oof_dual)

oof_res = np.load(DUAL_DIR / "oof_resnet_bag3.npy")
oof_ft = np.load(DUAL_DIR / "oof_ft_transformer_bag3.npy")
d2 = rl_asym(oof_res) - rl_asym(oof_ft)

oof_gb = np.load(BANK_DIR / "oof_gb_bag10.npy")
oof_ohk = np.load(BANK_DIR / "oof_gb_ohk.npy")
d3 = rl_asym(oof_gb) - rl_asym(oof_ohk)

oof_l3 = np.load(BANK_DIR / "oof_lgb_diglead_l3.npy")
oof_l4 = np.load(BANK_DIR / "oof_lgb_diglead_l4.npy")
d4 = rl_asym(oof_l3) - rl_asym(oof_l4)

oof_realmlp_bpe = np.load(WENI_DIR / "oof_weni_realmlp_bpe_v2.npy")
d5 = rl_asym(oof_realmlp_bpe) - z_apex

oof_stealth = np.load(EXP9_DIR / "oof_stealth_specialist.npy")
d6 = rl_asym(oof_stealth) - z_apex

oof_pseudo = np.load(EXP12_DIR / "oof_pseudo_lgb.npy")
d7 = rl_asym(oof_pseudo) - z_apex

oof_v3 = np.load(REALMLP_DIR / "oof_realmlp_v3.npy")
d8 = rl_asym(oof_v3) - z_apex

oof_exp14_delta = np.load(EXP14_DIR / "oof_exp14_specialist_delta.npy")
# normalize delta to logit scale
d9 = oof_exp14_delta - np.median(oof_exp14_delta)

oof_cb = np.load(CATBOOST_DIR / "oof_catboost_gpu_v2.npy")
d10 = rl_asym(oof_cb) - z_apex

deltas = [d1, d2, d3, d4, d5, d6, d7, d8, d9, d10]

# Initial parameters: 10 weights + r0 (gate center) + k (gate slope)
# V12 weights: [0.0279, 0.0671, 0.1636, 0.1441, 0.0176, 0.0143, 0.0006, -0.0120, 0.0, 0.0]
# Gate defaults: r0 = 0.20, k = 20.0
param_init = np.array([
    0.0279, 0.0671, 0.1636, 0.1441, 0.0176, 0.0143, 0.0006, -0.0120, 0.010, 0.010,
    0.20, 20.0
])

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def evaluate_pipeline(params):
    w = params[:10]
    r0 = np.clip(params[10], 0.05, 0.45)
    k = np.clip(params[11], 5.0, 50.0)
    
    delta_total = np.zeros_like(z_apex)
    for weight, d in zip(w, deltas):
        if abs(weight) > 1e-5:
            delta_total += weight * d
            
    gate = 1.0 / (1.0 + np.exp(-k * (r_base_oof - r0)))
    z_shield = z_apex + gate * delta_total
    r_shield = (rankdata(z_shield) - 0.5) / n_train
    r_cal = apply_manifold(r_shield, zall_mask)
    return roc_auc_score(y, r_cal)

auc_init = evaluate_pipeline(param_init)
print(f"\nInitial Shield V12 Baseline AUC: {auc_init:.6f}")

best_auc = [auc_init]
best_params = [param_init.copy()]
iteration = [0]

def objective(params):
    iteration[0] += 1
    w = params[:10]
    r0 = params[10]
    k = params[11]
    
    # Regularization penalties to prevent extreme overfit
    reg_w = 0.01 * np.sum(np.maximum(0, np.abs(w) - 0.35)**2)
    reg_r0 = 0.1 * ((r0 - 0.20)**2) if (r0 < 0.10 or r0 > 0.35) else 0.0
    reg_k = 0.001 * ((k - 20.0)**2) if (k < 10.0 or k > 35.0) else 0.0
    
    auc = evaluate_pipeline(params)
    score = -(auc - (reg_w + reg_r0 + reg_k))
    
    if auc > best_auc[0]:
        diff = (auc - auc_init) * 1e5
        best_auc[0] = auc
        best_params[0] = params.copy()
        print(f"  [Iter {iteration[0]:3d}] 🏆 New Peak AUC: {auc:.6f} ({diff:+.2f} pts) | r0={r0:.3f}, k={k:.1f} | Top weights: TabM={w[0]:.4f}, ResNet={w[1]:.4f}, Tree={w[2]:.4f}, L3={w[3]:.4f}, Exp14={w[8]:.4f}, CB={w[9]:.4f}")
        
    return score

print("\nStarting Nelder-Mead Continuous 10D Optimization on Stratified 5-Fold OOF...")
res = minimize(
    objective,
    param_init,
    method='Nelder-Mead',
    options={'maxiter': 180, 'xatol': 1e-3, 'fatol': 1e-6, 'disp': True}
)

best_p = res.x
final_auc = evaluate_pipeline(best_p)
best_w = best_p[:10]
best_r0 = float(np.clip(best_p[10], 0.05, 0.45))
best_k = float(np.clip(best_p[11], 5.0, 50.0))

# Compute fold-by-fold metrics
delta_total_opt = np.zeros_like(z_apex)
for weight, d in zip(best_w, deltas):
    delta_total_opt += weight * d
gate_opt = 1.0 / (1.0 + np.exp(-best_k * (r_base_oof - best_r0)))
z_shield_opt = z_apex + gate_opt * delta_total_opt
r_shield_opt = (rankdata(z_shield_opt) - 0.5) / n_train
oof_shield_v13 = apply_manifold(r_shield_opt, zall_mask)

fold_aucs = [roc_auc_score(y[va], oof_shield_v13[va]) for _, va in skf.split(train, y)]
mean_fold = np.mean(fold_aucs)
std_fold = np.std(fold_aucs)
final_pr = average_precision_score(y, oof_shield_v13)

print("\n" + "=" * 80)
print("🏆 SOVEREIGN SUMMIT PEAK CV SHIELD V13 OPTIMIZATION RESULTS:")
print(f"  Initial Pooled AUC (Shield V12): {auc_init:.6f}")
print(f"  Final Optimal Pooled AUC:        {final_auc:.6f} (+{(final_auc - auc_init)*1e5:+.2f} pts)")
print(f"  Mean Fold ROC-AUC:               {mean_fold:.6f} (+/- {std_fold:.6f}) (+{(mean_fold - 0.952945)*1e5:+.2f} pts over V12)")
print(f"  Pooled PR-AUC:                   {final_pr:.6f}")
print("  Fold Breakdown:")
for f, a in enumerate(fold_aucs):
    print(f"    Fold {f}: {a:.6f}")
print(f"\n  Optimal 10D Weights: {np.round(best_w, 4).tolist()}")
print(f"  Optimal Sigmoid Gate: r0 = {best_r0:.4f}, k = {best_k:.4f}")
print(f"  Total Runtime: {time.time()-t0:.1f}s")
print("=" * 80)

# Save optimal parameters and OOF
out_data = {
    "weights": [float(x) for x in best_w],
    "r0": best_r0,
    "k": best_k,
    "pooled_auc": float(final_auc),
    "mean_fold_auc": float(mean_fold),
    "std_fold_auc": float(std_fold),
    "pr_auc": float(final_pr)
}
with open(EXP_DIR / "shield_v13_params.json", "w") as f:
    json.dump(out_data, f, indent=2)

oof_v13_path = OOF_DIR / f"oof_sovereign_cv{int(final_auc*1e6)}_shield_v13.npy"
np.save(oof_v13_path, oof_shield_v13)
print(f"Saved Shield V13 OOF: {oof_v13_path}")
