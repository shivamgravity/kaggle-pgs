#!/usr/bin/env python3
"""
================================================================================
Ultra-Fast Candidate Basis Vector & Interaction Screening for Shield V21.
Baseline: 30D Basis (Shield V20) + Gold-Standard ZALL_21 Manifold = 0.953216 CV.
================================================================================
Screening 16 Novel Architectures & Higher-Order Covariances:
  1. Covariance d1 x d25 (First-Party TabM x RealMLP RawDig)
  2. Covariance d26 x d2 (TabPFN V4 LGB x ResNet Entity Embeddings)
  3. Covariance d26 x d20 (TabPFN V4 LGB x Weni TabM BPE)
  4. Covariance d5 x d21 (Weni RealMLP BPE x EBM Dig GAM)
  5. Covariance d17 x d26 (Bizzi GLM/XGB2 x TabPFN V4 LGB)
  6. Covariance d18 x d25 (TabM PWL/Bizzi LGB4 x RealMLP RawDig)
  7. Covariance d26 x d25 (TabPFN V4 LGB x RealMLP RawDig)
  8. Covariance d27 x d28 (First-Party TabM/TabPFN x ResNet/RealMLP)
  9. Covariance d3 x d26 (GB Bag10/OHK x TabPFN V4 LGB)
  10. Covariance d4 x d25 (LGB DigLead L3/L4 x RealMLP RawDig)
  11. MegaYak GLM Boost XGBoost vs Apex (megayak_digit/oof_glm_boost_xgb.npy)
  12. MegaYak 20-Digit Target-Encoded LightGBM vs Apex (megayak_digit/oof_lgb_te20.npy)
  13. MegaYak Language Model GPT-2 vs Apex (megayak_lm/lm_oof.npy)
  14. Nonlinear Bounded Tanh: tanh(d1) x d26
  15. Nonlinear Power Scale: sign(d26) * |d26|^1.5
  16. Nonlinear Asymmetric Rectification: ReLU(d27) - ReLU(-d28)
================================================================================
"""

import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "dataset"
EXP_DIR = ROOT_DIR / "code/experiments"
SUB_DIR = ROOT_DIR / "submission"
TABM_DIR = ROOT_DIR / "code/tabm_gpu/output"
TABM_V3_DIR = ROOT_DIR / "code/tabm_gpu_v3/output"
DUAL_DIR = ROOT_DIR / "code/dual_neural_multiseed/output"
BANK_DIR = ROOT_DIR / "external_models/oof_bank"
WENI_DIR = ROOT_DIR / "external_models/weni_bpe_pack"
EXP9_DIR = ROOT_DIR / "code/exp9_stealth_fraud_specialist/output"
EXP12_DIR = ROOT_DIR / "code/experiments/exp12_output"
EXP14_DIR = ROOT_DIR / "code/experiments/exp14_output"
REALMLP_DIR = ROOT_DIR / "code/realmlp_gpu_v3/output"
CATBOOST_DIR = ROOT_DIR / "code/catboost_gpu_v2/output"
YK_DIR = ROOT_DIR / "external_models/yekenot_tabm_pytabkit"
EXP7_DIR = ROOT_DIR / "code/exp7_neural_margin_embeddings/output"
BIZZI_DIR = ROOT_DIR / "external_models/bizziberri"
TABPFN_DIR = ROOT_DIR / "external_models/tabpfn"
MEGAYAK_DIG_DIR = ROOT_DIR / "external_models/megayak_digit"
MEGAYAK_LM_DIR = ROOT_DIR / "external_models/megayak_lm"

t0 = time.time()
print("=" * 80, flush=True)
print("🔍 LAUNCHING ULTRA-FAST SHIELD V21 BASIS & COVARIANCE SCREENING (ZALL_21)", flush=True)
print("=" * 80, flush=True)

train = pd.read_csv(DATA_DIR / "train.csv")
y = train["is_fraud"].values.astype(int)
n_train = len(y)

# Load Gold-Standard ZALL_21 mask
zall21_mask = np.load(EXP_DIR / "zall_21_train_mask.npy")
print(f"ZALL_21 Manifold Active: {zall21_mask.sum():,} ({zall21_mask.mean():.2%}) | Frauds: {y[zall21_mask].sum()}", flush=True)

# Load Shield V20 parameters
with open(EXP_DIR / "shield_v20_params.json", "r") as f:
    p20 = json.load(f)

w20 = np.array(p20["weights"])
alpha = p20["alpha"]
r0 = p20["r0"]
k = p20["k"]

def rl_asym_fixed(r: np.ndarray, alpha_val: float) -> np.ndarray:
    r_scaled = r ** alpha_val
    r_scaled = np.clip(r_scaled, 1e-7, 1.0 - 1e-7)
    return np.log(r_scaled / (1.0 - r_scaled))

def apply_manifold(preds: np.ndarray, mask: np.ndarray) -> np.ndarray:
    n_total = len(preds)
    n_zero = mask.sum()
    r = np.zeros(n_total, dtype=np.float64)
    r[mask] = (rankdata(preds[mask]) - 0.5) / n_total
    r[~mask] = (n_zero + rankdata(preds[~mask]) - 0.5) / n_total
    return r

# Reconstruct 30D base vectors
print("Reconstructing 30D Shield V20 base engine...", flush=True)
oof_apex = np.load(SUB_DIR / "oof_grand_apex_mega_ensemble.npy")
r_apex = (rankdata(oof_apex) - 0.5) / n_train
z_apex = rl_asym_fixed(r_apex, alpha)

d = []
oof_tabm = np.load(TABM_DIR / "oof_tabm.npy")
oof_dual = np.load(DUAL_DIR / "oof_dual_neural_bag3.npy")
d1 = rl_asym_fixed((rankdata(oof_tabm)-0.5)/n_train, alpha) - rl_asym_fixed((rankdata(oof_dual)-0.5)/n_train, alpha)
d.append(d1)

oof_res = np.load(DUAL_DIR / "oof_resnet_bag3.npy")
oof_ft = np.load(DUAL_DIR / "oof_ft_transformer_bag3.npy")
d2 = rl_asym_fixed((rankdata(oof_res)-0.5)/n_train, alpha) - rl_asym_fixed((rankdata(oof_ft)-0.5)/n_train, alpha)
d.append(d2)

oof_gb = np.load(BANK_DIR / "oof_gb_bag10.npy")
oof_ohk = np.load(BANK_DIR / "oof_gb_ohk.npy")
d3 = rl_asym_fixed((rankdata(oof_gb)-0.5)/n_train, alpha) - rl_asym_fixed((rankdata(oof_ohk)-0.5)/n_train, alpha)
d.append(d3)

oof_l3 = np.load(BANK_DIR / "oof_lgb_diglead_l3.npy")
oof_l4 = np.load(BANK_DIR / "oof_lgb_diglead_l4.npy")
r_l3 = (rankdata(oof_l3)-0.5)/n_train
r_l4 = (rankdata(oof_l4)-0.5)/n_train
d4 = rl_asym_fixed(r_l3, alpha) - rl_asym_fixed(r_l4, alpha)
d.append(d4)

oof_bpe = np.load(WENI_DIR / "oof_weni_realmlp_bpe_v2.npy")
d5 = rl_asym_fixed((rankdata(oof_bpe)-0.5)/n_train, alpha) - z_apex
d.append(d5)

oof_stealth = np.load(EXP9_DIR / "oof_stealth_specialist.npy")
d.append(rl_asym_fixed((rankdata(oof_stealth)-0.5)/n_train, alpha) - z_apex)

oof_pseudo = np.load(EXP12_DIR / "oof_pseudo_lgb.npy")
d.append(rl_asym_fixed((rankdata(oof_pseudo)-0.5)/n_train, alpha) - z_apex)

oof_v3 = np.load(REALMLP_DIR / "oof_realmlp_v3.npy")
d8 = rl_asym_fixed((rankdata(oof_v3)-0.5)/n_train, alpha) - z_apex
d.append(d8)

oof_exp14_delta = np.load(EXP14_DIR / "oof_exp14_specialist_delta.npy")
d.append(oof_exp14_delta - float(np.median(oof_exp14_delta)))

oof_cb = np.load(CATBOOST_DIR / "oof_catboost_gpu_v2.npy")
d.append(rl_asym_fixed((rankdata(oof_cb)-0.5)/n_train, alpha) - z_apex)

df_yk = pd.read_csv(YK_DIR / "oof_preds.csv")
d11 = rl_asym_fixed((rankdata(df_yk["is_fraud"].values)-0.5)/n_train, alpha) - z_apex
d.append(d11)

oof_exp7 = np.load(EXP7_DIR / "oof_exp7_neural.npy")
d.append(rl_asym_fixed((rankdata(oof_exp7)-0.5)/n_train, alpha) - z_apex)

oof_gbe = np.load(BANK_DIR / "oof_gbe_bag3.npy")
oof_gbx = np.load(BANK_DIR / "oof_gbx_bag5.npy")
d.append(rl_asym_fixed((rankdata(oof_gbe)-0.5)/n_train, alpha) - rl_asym_fixed((rankdata(oof_gbx)-0.5)/n_train, alpha))

b_df = pd.read_csv(BIZZI_DIR / "oof.csv")
r_bizzi_lgb4 = (rankdata(b_df["lgb4"].values) - 0.5) / n_train
r_bizzi_xgb2 = (rankdata(b_df["xgb2"].values) - 0.5) / n_train
r_bizzi_glm = (rankdata(b_df["glmboost"].values) - 0.5) / n_train
d.append(rl_asym_fixed(r_bizzi_lgb4, alpha) - z_apex)
d.append(rl_asym_fixed(r_bizzi_xgb2, alpha) - z_apex)

oof_tabm_pwl = np.load(TABM_V3_DIR / "oof_tabm_pwl_v3.npy")
r_tabm_pwl = (rankdata(oof_tabm_pwl) - 0.5) / n_train
d.append(rl_asym_fixed(r_tabm_pwl, alpha) - z_apex)

d17 = rl_asym_fixed(r_bizzi_glm, alpha) - rl_asym_fixed(r_bizzi_xgb2, alpha)
d18 = rl_asym_fixed(r_tabm_pwl, alpha) - rl_asym_fixed(r_bizzi_lgb4, alpha)
d.append(d17)
d.append(d18)

oof_lgb_l2 = np.load(BANK_DIR / "oof_lgb_diglead_l2.npy")
r_lgb_l2 = (rankdata(oof_lgb_l2) - 0.5) / n_train
d19 = rl_asym_fixed(r_lgb_l2, alpha) - rl_asym_fixed(r_l4, alpha)
d.append(d19)

oof_weni_tabm_bpe = np.load(WENI_DIR / "oof_weni_tabm_bpe.npy")
r_weni_tabm_bpe = (rankdata(oof_weni_tabm_bpe) - 0.5) / n_train
d20 = rl_asym_fixed(r_weni_tabm_bpe, alpha) - rl_asym_fixed(r_tabm_pwl, alpha)
d.append(d20)

oof_ebm_dig = np.load(BANK_DIR / "oof_ebm_dig_bag.npy")
d21 = rl_asym_fixed((rankdata(oof_ebm_dig)-0.5)/n_train, alpha) - z_apex
d.append(d21)

oof_realmlp_dig = np.load(BANK_DIR / "oof_realmlp_dig.npy")
d.append(rl_asym_fixed((rankdata(oof_realmlp_dig)-0.5)/n_train, alpha) - z_apex)

d23_raw = d17 * d18
d23 = d23_raw / (np.std(d23_raw) + 1e-7)
d.append(d23)

d24_raw = d18 * d19
d24 = d24_raw / (np.std(d24_raw) + 1e-7)
d.append(d24)

oof_realmlp_rawdig = np.load(BANK_DIR / "oof_realmlp_rawdig.npy")
d25 = rl_asym_fixed((rankdata(oof_realmlp_rawdig)-0.5)/n_train, alpha) - z_apex
d.append(d25)

tabpfn_df = pd.read_csv(TABPFN_DIR / "pair_oof_v4_lgb_tuned.csv")
d26 = rl_asym_fixed((rankdata(tabpfn_df["is_fraud"].values)-0.5)/n_train, alpha) - z_apex
d.append(d26)

d27_raw = d1 * d26
d27 = d27_raw / (np.std(d27_raw) + 1e-7)
d.append(d27)

d28_raw = d2 * d25
d28 = d28_raw / (np.std(d28_raw) + 1e-7)
d.append(d28)

oof_my_cnt = np.load(MEGAYAK_DIG_DIR / "oof_glm_cnt.npy")
d29 = rl_asym_fixed((rankdata(oof_my_cnt)-0.5)/n_train, alpha) - z_apex
d.append(d29)

d30_raw = d20 * d21
d30 = d30_raw / (np.std(d30_raw) + 1e-7)
d.append(d30)

assert len(d) == 30, f"Expected 30 dimensions, got {len(d)}"

# Compute base delta & gated predictions
delta_base = sum(w20[i] * d[i] for i in range(30))
gate_base = 1.0 / (1.0 + np.exp(-k * (r_apex - r0)))
z_shield_base = z_apex + gate_base * delta_base

base_cal = apply_manifold(z_shield_base, zall21_mask)
base_auc = roc_auc_score(y, base_cal)
print(f"Base 30D Shield V20 CV (ZALL_21): {base_auc:.6f}", flush=True)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_aucs_base = [roc_auc_score(y[va], base_cal[va]) for _, va in skf.split(train, y)]
print(f"Base Mean Fold AUC: {np.mean(fold_aucs_base):.6f} (+/- {np.std(fold_aucs_base):.6f})\n", flush=True)

# Define 16 Candidates for Shield V21 Screening:
candidates = {}

# 1. d1 x d25 (First-Party TabM x RealMLP RawDig)
c1_raw = d1 * d25
candidates["Interaction_d1_x_d25"] = c1_raw / (np.std(c1_raw) + 1e-7)

# 2. d26 x d2 (TabPFN V4 LGB x ResNet Entity Embeddings)
c2_raw = d26 * d2
candidates["Interaction_d26_x_d2"] = c2_raw / (np.std(c2_raw) + 1e-7)

# 3. d26 x d20 (TabPFN V4 LGB x Weni TabM BPE)
c3_raw = d26 * d20
candidates["Interaction_d26_x_d20"] = c3_raw / (np.std(c3_raw) + 1e-7)

# 4. d5 x d21 (Weni RealMLP BPE x EBM Dig GAM)
c4_raw = d5 * d21
candidates["Interaction_d5_x_d21"] = c4_raw / (np.std(c4_raw) + 1e-7)

# 5. d17 x d26 (Bizzi GLM/XGB2 x TabPFN V4 LGB)
c5_raw = d17 * d26
candidates["Interaction_d17_x_d26"] = c5_raw / (np.std(c5_raw) + 1e-7)

# 6. d18 x d25 (TabM PWL/Bizzi LGB4 x RealMLP RawDig)
c6_raw = d18 * d25
candidates["Interaction_d18_x_d25"] = c6_raw / (np.std(c6_raw) + 1e-7)

# 7. d26 x d25 (TabPFN V4 LGB x RealMLP RawDig)
c7_raw = d26 * d25
candidates["Interaction_d26_x_d25"] = c7_raw / (np.std(c7_raw) + 1e-7)

# 8. d27 x d28 (Covariance of V20 Interaction Winners)
c8_raw = d27 * d28
candidates["Interaction_d27_x_d28"] = c8_raw / (np.std(c8_raw) + 1e-7)

# 9. d3 x d26 (GB Bag10/OHK x TabPFN V4 LGB)
c9_raw = d3 * d26
candidates["Interaction_d3_x_d26"] = c9_raw / (np.std(c9_raw) + 1e-7)

# 10. d4 x d25 (LGB DigLead L3/L4 x RealMLP RawDig)
c10_raw = d4 * d25
candidates["Interaction_d4_x_d25"] = c10_raw / (np.std(c10_raw) + 1e-7)

# 11. MegaYak GLM Boost XGBoost vs Apex
oof_glm_xgb = np.load(MEGAYAK_DIG_DIR / "oof_glm_boost_xgb.npy")
candidates["MegaYak_GLM_Boost_XGB_vs_Apex"] = rl_asym_fixed((rankdata(oof_glm_xgb)-0.5)/n_train, alpha) - z_apex

# 12. MegaYak 20-Digit Target-Encoded LightGBM vs Apex
oof_lgb_te20 = np.load(MEGAYAK_DIG_DIR / "oof_lgb_te20.npy")
candidates["MegaYak_LGB_TE20_vs_Apex"] = rl_asym_fixed((rankdata(oof_lgb_te20)-0.5)/n_train, alpha) - z_apex

# 13. MegaYak Language Model GPT-2 vs Apex
oof_lm = np.load(MEGAYAK_LM_DIR / "lm_oof.npy")
candidates["MegaYak_LM_GPT2_vs_Apex"] = rl_asym_fixed((rankdata(oof_lm)-0.5)/n_train, alpha) - z_apex

# 14. Nonlinear Bounded Tanh: tanh(d1) x d26
c14_raw = np.tanh(d1) * d26
candidates["Nonlinear_Tanh_d1_x_d26"] = c14_raw / (np.std(c14_raw) + 1e-7)

# 15. Nonlinear Power Scale: sign(d26) * |d26|^1.5
c15_raw = np.sign(d26) * (np.abs(d26) ** 1.5)
candidates["Nonlinear_Power_Scale_d26"] = c15_raw / (np.std(c15_raw) + 1e-7)

# 16. Nonlinear Asymmetric Rectification: ReLU(d27) - ReLU(-d28)
c16_raw = np.maximum(0, d27) - np.maximum(0, -d28)
candidates["Nonlinear_Rectified_d27_d28"] = c16_raw / (np.std(c16_raw) + 1e-7)

print(f"Screening {len(candidates)} candidate vectors via 1D line search...", flush=True)

search_weights = [-0.10, -0.06, -0.03, -0.01, 0.01, 0.03, 0.06, 0.10]
results = []

for idx, (name, vec) in enumerate(candidates.items(), 1):
    t_c0 = time.time()
    vec_norm = vec / (np.std(vec) + 1e-7)
    
    best_cand_auc = base_auc
    best_cand_w = 0.0
    
    for w_test in search_weights:
        z_cand = z_shield_base + gate_base * (w_test * vec_norm)
        cand_cal = apply_manifold(z_cand, zall21_mask)
        cand_auc = roc_auc_score(y, cand_cal)
        if cand_auc > best_cand_auc:
            best_cand_auc = cand_auc
            best_cand_w = w_test

    diff = (best_cand_auc - base_auc) * 1e5
    
    # 5-fold evaluation for best weight
    if best_cand_w != 0.0:
        z_best = z_shield_base + gate_base * (best_cand_w * vec_norm)
        best_cal = apply_manifold(z_best, zall21_mask)
        fold_aucs = [roc_auc_score(y[va], best_cal[va]) for _, va in skf.split(train, y)]
        mean_fold_auc = np.mean(fold_aucs)
        std_fold_auc = np.std(fold_aucs)
    else:
        mean_fold_auc = np.mean(fold_aucs_base)
        std_fold_auc = np.std(fold_aucs_base)
        
    status = "WINNER 🏆" if diff > 0.05 else ("MARGINAL" if diff > 0 else "NO LIFT")
    print(f"[{idx:2d}/{len(candidates)}] {name:32s} | w={best_cand_w:+6.2f} | AUC: {best_cand_auc:.6f} ({diff:+.2f} pts) | Fold Mean: {mean_fold_auc:.6f} | {status} ({time.time()-t_c0:.1f}s)", flush=True)
    
    results.append({
        "name": name,
        "weight": best_cand_w,
        "pooled_auc": float(best_cand_auc),
        "lift_pts": float(diff),
        "mean_fold_auc": float(mean_fold_auc),
        "std_fold_auc": float(std_fold_auc),
        "status": status
    })

# Sort results by lift
results_sorted = sorted(results, key=lambda x: x["lift_pts"], reverse=True)

print("\n" + "=" * 80, flush=True)
print("🏆 TOP RANKED SHIELD V21 CANDIDATE BASIS VECTORS (BY LIFT):", flush=True)
print("=" * 80, flush=True)
for r in results_sorted:
    print(f"  {r['name']:32s} | Lift: {r['lift_pts']:+5.2f} pts | AUC: {r['pooled_auc']:.6f} | Fold Mean: {r['mean_fold_auc']:.6f} | w={r['weight']:+.2f}", flush=True)
print("=" * 80, flush=True)

out_json = EXP_DIR / "candidate_basis_v21_screening.json"
with open(out_json, "w") as f:
    json.dump(results_sorted, f, indent=2)
print(f"✅ Saved screening results to: {out_json}", flush=True)
print(f"Screening completed in {time.time()-t0:.1f}s.", flush=True)
