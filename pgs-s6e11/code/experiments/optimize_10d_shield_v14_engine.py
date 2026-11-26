#!/usr/bin/env python3
"""
Continuous 10-Dimensional Directional Engine Optimizer under ZALL_19+Z3 (Shield V14).
Jointly optimizes:
  - 10 Architectural vector weights:
      d1 : TabM GPU
      d2 : PyTorch ResNet Entity-Embeddings
      d3 : 10-Bag GBDT Tree Diversity
      d4 : Shallow Tree L3 Regularization
      d5 : RealMLP BPE V2 Tokenized Neural
      d6 : Exp 9 Stealth Specialist
      d7 : Exp 12 Pseudo Booster
      d8 : RealMLP V3
      d9 : Exp 14 Battleground Residual Specialist
      d10: CatBoost GPU V2
  - Sigmoid Gating Parameters: center r0 and steepness k
  - Asymmetric Power Scaling Exponent: alpha

Under the certified 76,678-account ZALL_19+Z3 Zero-Fraud Manifold (10.95% coverage, 0 frauds across 5 folds).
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
RULES_JSON_V19 = EXP_DIR / "zall_19_rules.json"

EXP9_DIR = ROOT_DIR / "code/exp9_stealth_fraud_specialist/output"
EXP12_DIR = ROOT_DIR / "code/experiments/exp12_output"
EXP14_DIR = ROOT_DIR / "code/experiments/exp14_output"
WENI_DIR = ROOT_DIR / "external_models/weni_bpe_pack"
DUAL_DIR = ROOT_DIR / "code/dual_neural_multiseed/output"
TABM_DIR = ROOT_DIR / "code/tabm_gpu/output"
BANK_DIR = ROOT_DIR / "external_models/oof_bank"
REALMLP_DIR = ROOT_DIR / "code/realmlp_gpu_v3/output"
CATBOOST_DIR = ROOT_DIR / "code/catboost_gpu_v2/output"

def rl_asym_fixed(r: np.ndarray, alpha: float) -> np.ndarray:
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

def compute_zall_19_z3(df, clean):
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

    with open(RULES_JSON_V19, "r") as f:
        rules_v19 = json.load(f)
    for r in rules_v19:
        cond = clean & (mr_arr <= r["mr"]) & (vel_arr <= r["vel"]) & (amt_arr <= r["amt"])
        for col, val in zip(r["cols"], r["vals"]):
            cond &= (df[col].to_numpy() == val)
        mask |= cond
        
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
print("🚀 LAUNCHING 10D CONTINUOUS SHIELD V14 ENGINE OPTIMIZER (ZALL_19)")
print("=" * 80)

print("Loading dataset and base masks...")
train = pd.read_csv(DATA_DIR / "train.csv")
y = train["is_fraud"].values.astype(int)
n_train = len(y)

clean_tr = get_clean(train)
zall_mask = compute_zall_19_z3(train, clean_tr)
print(f"ZALL_19+Z3 Manifold Active: {zall_mask.sum():,} ({zall_mask.mean():.2%}) | Frauds: {y[zall_mask].sum()}")

# 1. Base Apex & Components Rank Data
print("Loading raw model predictions and ranking...")
oof_apex = np.load(SUB_DIR / "oof_grand_apex_mega_ensemble.npy")
r_apex = (rankdata(oof_apex) - 0.5) / len(oof_apex)

oof_tabm = np.load(TABM_DIR / "oof_tabm.npy")
r_tabm = (rankdata(oof_tabm) - 0.5) / len(oof_tabm)

oof_dual = np.load(DUAL_DIR / "oof_dual_neural_bag3.npy")
r_dual = (rankdata(oof_dual) - 0.5) / len(oof_dual)

oof_res = np.load(DUAL_DIR / "oof_resnet_bag3.npy")
r_res = (rankdata(oof_res) - 0.5) / len(oof_res)

oof_ft = np.load(DUAL_DIR / "oof_ft_transformer_bag3.npy")
r_ft = (rankdata(oof_ft) - 0.5) / len(oof_ft)

oof_gb = np.load(BANK_DIR / "oof_gb_bag10.npy")
r_gb = (rankdata(oof_gb) - 0.5) / len(oof_gb)

oof_ohk = np.load(BANK_DIR / "oof_gb_ohk.npy")
r_ohk = (rankdata(oof_ohk) - 0.5) / len(oof_ohk)

oof_l3 = np.load(BANK_DIR / "oof_lgb_diglead_l3.npy")
r_l3 = (rankdata(oof_l3) - 0.5) / len(oof_l3)

oof_l4 = np.load(BANK_DIR / "oof_lgb_diglead_l4.npy")
r_l4 = (rankdata(oof_l4) - 0.5) / len(oof_l4)

oof_realmlp_bpe = np.load(WENI_DIR / "oof_weni_realmlp_bpe_v2.npy")
r_bpe = (rankdata(oof_realmlp_bpe) - 0.5) / len(oof_realmlp_bpe)

oof_stealth = np.load(EXP9_DIR / "oof_stealth_specialist.npy")
r_stealth = (rankdata(oof_stealth) - 0.5) / len(oof_stealth)

oof_pseudo = np.load(EXP12_DIR / "oof_pseudo_lgb.npy")
r_pseudo = (rankdata(oof_pseudo) - 0.5) / len(oof_pseudo)

oof_v3 = np.load(REALMLP_DIR / "oof_realmlp_v3.npy")
r_v3 = (rankdata(oof_v3) - 0.5) / len(oof_v3)

oof_exp14_delta = np.load(EXP14_DIR / "oof_exp14_specialist_delta.npy")
exp14_med = float(np.median(oof_exp14_delta))
d9_norm = oof_exp14_delta - exp14_med

oof_cb = np.load(CATBOOST_DIR / "oof_catboost_gpu_v2.npy")
r_cb = (rankdata(oof_cb) - 0.5) / len(oof_cb)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Parameters: w0..w9 (10 weights) + r0 (gate center) + k (gate steepness) + alpha
# Starting parameters from Shield V13:
param_init = np.array([
    0.0273, 0.0687, 0.1819, 0.0921, 0.0154, 0.0035, 0.0007, -0.0242, 0.0106, 0.0030,
    0.2181, 34.9247, 3.50
])

def evaluate_pipeline(params):
    w = params[:10]
    r0 = np.clip(params[10], 0.08, 0.40)
    k = np.clip(params[11], 10.0, 50.0)
    alpha = np.clip(params[12], 2.8, 4.2)
    
    # Compute transformed vectors under alpha
    z_apex = rl_asym_fixed(r_apex, alpha)
    d1 = rl_asym_fixed(r_tabm, alpha) - rl_asym_fixed(r_dual, alpha)
    d2 = rl_asym_fixed(r_res, alpha) - rl_asym_fixed(r_ft, alpha)
    d3 = rl_asym_fixed(r_gb, alpha) - rl_asym_fixed(r_ohk, alpha)
    d4 = rl_asym_fixed(r_l3, alpha) - rl_asym_fixed(r_l4, alpha)
    d5 = rl_asym_fixed(r_bpe, alpha) - z_apex
    d6 = rl_asym_fixed(r_stealth, alpha) - z_apex
    d7 = rl_asym_fixed(r_pseudo, alpha) - z_apex
    d8 = rl_asym_fixed(r_v3, alpha) - z_apex
    d9 = d9_norm
    d10 = rl_asym_fixed(r_cb, alpha) - z_apex
    
    delta_total = (w[0]*d1 + w[1]*d2 + w[2]*d3 + w[3]*d4 + 
                   w[4]*d5 + w[5]*d6 + w[6]*d7 + w[7]*d8 + 
                   w[8]*d9 + w[9]*d10)
                   
    gate = 1.0 / (1.0 + np.exp(-k * (r_apex - r0)))
    z_shield = z_apex + gate * delta_total
    r_shield = (rankdata(z_shield) - 0.5) / n_train
    r_cal = apply_manifold(r_shield, zall_mask)
    return roc_auc_score(y, r_cal)

auc_init = evaluate_pipeline(param_init)
print(f"\nInitial Shield V13 under ZALL_19 Baseline AUC: {auc_init:.6f}")

best_auc = [auc_init]
best_params = [param_init.copy()]
iteration = [0]

def objective(params):
    iteration[0] += 1
    w = params[:10]
    r0 = params[10]
    k = params[11]
    alpha = params[12]
    
    reg_w = 0.01 * np.sum(np.maximum(0, np.abs(w) - 0.35)**2)
    reg_r0 = 0.1 * ((r0 - 0.22)**2) if (r0 < 0.10 or r0 > 0.35) else 0.0
    reg_k = 0.001 * ((k - 35.0)**2) if (k < 15.0 or k > 45.0) else 0.0
    reg_alpha = 0.05 * ((alpha - 3.5)**2) if (alpha < 3.0 or alpha > 4.0) else 0.0
    
    auc = evaluate_pipeline(params)
    score = -(auc - (reg_w + reg_r0 + reg_k + reg_alpha))
    
    if auc > best_auc[0]:
        diff = (auc - auc_init) * 1e5
        best_auc[0] = auc
        best_params[0] = params.copy()
        print(f"  [Iter {iteration[0]:3d}] 🏆 New Peak AUC: {auc:.6f} ({diff:+.2f} pts) | alpha={alpha:.3f}, r0={r0:.3f}, k={k:.1f} | TabM={w[0]:.4f}, ResNet={w[1]:.4f}, Tree={w[2]:.4f}, L3={w[3]:.4f}, Exp14={w[8]:.4f}")
        
    return score

print("\nStarting Nelder-Mead Continuous 10D + Gate + Alpha Optimization on Stratified 5-Fold OOF...")
res = minimize(
    objective,
    param_init,
    method='Nelder-Mead',
    options={'maxiter': 200, 'xatol': 1e-3, 'fatol': 1e-6, 'disp': True}
)

best_p = res.x
final_auc = evaluate_pipeline(best_p)
best_w = best_p[:10]
best_r0 = float(np.clip(best_p[10], 0.08, 0.40))
best_k = float(np.clip(best_p[11], 10.0, 50.0))
best_alpha = float(np.clip(best_p[12], 2.8, 4.2))

# Compute fold-by-fold metrics
z_apex_opt = rl_asym_fixed(r_apex, best_alpha)
d1_opt = rl_asym_fixed(r_tabm, best_alpha) - rl_asym_fixed(r_dual, best_alpha)
d2_opt = rl_asym_fixed(r_res, best_alpha) - rl_asym_fixed(r_ft, best_alpha)
d3_opt = rl_asym_fixed(r_gb, best_alpha) - rl_asym_fixed(r_ohk, best_alpha)
d4_opt = rl_asym_fixed(r_l3, best_alpha) - rl_asym_fixed(r_l4, best_alpha)
d5_opt = rl_asym_fixed(r_bpe, best_alpha) - z_apex_opt
d6_opt = rl_asym_fixed(r_stealth, best_alpha) - z_apex_opt
d7_opt = rl_asym_fixed(r_pseudo, best_alpha) - z_apex_opt
d8_opt = rl_asym_fixed(r_v3, best_alpha) - z_apex_opt
d9_opt = d9_norm
d10_opt = rl_asym_fixed(r_cb, best_alpha) - z_apex_opt

delta_total_opt = (best_w[0]*d1_opt + best_w[1]*d2_opt + best_w[2]*d3_opt + best_w[3]*d4_opt + 
                   best_w[4]*d5_opt + best_w[5]*d6_opt + best_w[6]*d7_opt + best_w[7]*d8_opt + 
                   best_w[8]*d9_opt + best_w[9]*d10_opt)
gate_opt = 1.0 / (1.0 + np.exp(-best_k * (r_apex - best_r0)))
z_shield_opt = z_apex_opt + gate_opt * delta_total_opt
r_shield_opt = (rankdata(z_shield_opt) - 0.5) / n_train
oof_shield_v14 = apply_manifold(r_shield_opt, zall_mask)

fold_aucs = [roc_auc_score(y[va], oof_shield_v14[va]) for _, va in skf.split(train, y)]
mean_fold = np.mean(fold_aucs)
std_fold = np.std(fold_aucs)
final_pr = average_precision_score(y, oof_shield_v14)

print("\n" + "=" * 80)
print("🏆 SOVEREIGN SUMMIT PEAK CV SHIELD V14 OPTIMIZATION RESULTS:")
print(f"  Initial Pooled AUC:              {auc_init:.6f}")
print(f"  Final Optimal Pooled AUC:        {final_auc:.6f} (+{(final_auc - auc_init)*1e5:+.2f} pts)")
print(f"  Mean Fold ROC-AUC:               {mean_fold:.6f} (+/- {std_fold:.6f}) (+{(mean_fold - 0.952951)*1e5:+.2f} pts over V13)")
print(f"  Pooled PR-AUC:                   {final_pr:.6f}")
print("  Fold Breakdown:")
for f, a in enumerate(fold_aucs):
    print(f"    Fold {f}: {a:.6f}")
print(f"\n  Optimal 10D Weights: {np.round(best_w, 4).tolist()}")
print(f"  Optimal Sigmoid Gate: r0 = {best_r0:.4f}, k = {best_k:.4f}")
print(f"  Optimal Alpha:        {best_alpha:.4f}")
print(f"  Total Runtime: {time.time()-t0:.1f}s")
print("=" * 80)

# Save optimal parameters and OOF
out_data = {
    "weights": [float(x) for x in best_w],
    "r0": best_r0,
    "k": best_k,
    "alpha": best_alpha,
    "pooled_auc": float(final_auc),
    "mean_fold_auc": float(mean_fold),
    "std_fold_auc": float(std_fold),
    "pr_auc": float(final_pr)
}
with open(EXP_DIR / "shield_v14_params.json", "w") as f:
    json.dump(out_data, f, indent=2)

oof_v14_path = OOF_DIR / f"oof_sovereign_cv{int(final_auc*1e6)}_shield_v14.npy"
np.save(oof_v14_path, oof_shield_v14)
print(f"Saved Shield V14 OOF: {oof_v14_path}")
