#!/usr/bin/env python3
"""
Comprehensive Candidate Basis Vector Screening for Shield V18.
Baseline: 18D Basis (Shield V17) + ZALL_21 Manifold = 0.953076 CV.
Evaluates novel architectural families:
  - EBM (Explainable Boosting Machine / Generalized Additive Models)
  - Neural GBN (Gated Bagged Neural Network)
  - Weni BPE Tokenized Models (TabM, CatBoost, LightGBM)
  - TabPFN Foundation Tabular Prior-data Fitted Networks
  - RealMLP Digit Tokenized Embeddings
  - Pure GLM vs Tree Contrasts
  - Digit XGBoost vs Feature Engineered XGBoost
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

t0 = time.time()
print("=" * 80)
print("🔍 LAUNCHING SHIELD V18 CANDIDATE BASIS SCREENING ENGINE")
print("=" * 80)

train = pd.read_csv(DATA_DIR / "train.csv")
y = train["is_fraud"].values.astype(int)
n_train = len(y)

# Load Shield V17 params
with open(EXP_DIR / "shield_v17_params.json", "r") as f:
    params = json.load(f)

w18 = np.array(params["weights"])
alpha = params["alpha"]
r0 = params["r0"]
k = params["k"]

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

# Reconstruct 18D base vectors
print("Reconstructing 18D Shield V17 base engine...")
oof_apex = np.load(SUB_DIR / "oof_grand_apex_mega_ensemble.npy")
r_apex = (rankdata(oof_apex) - 0.5) / n_train
z_apex = rl_asym_fixed(r_apex, alpha)

d = []
oof_tabm = np.load(TABM_DIR / "oof_tabm.npy")
oof_dual = np.load(DUAL_DIR / "oof_dual_neural_bag3.npy")
d.append(rl_asym_fixed((rankdata(oof_tabm)-0.5)/n_train, alpha) - rl_asym_fixed((rankdata(oof_dual)-0.5)/n_train, alpha))

oof_res = np.load(DUAL_DIR / "oof_resnet_bag3.npy")
oof_ft = np.load(DUAL_DIR / "oof_ft_transformer_bag3.npy")
d.append(rl_asym_fixed((rankdata(oof_res)-0.5)/n_train, alpha) - rl_asym_fixed((rankdata(oof_ft)-0.5)/n_train, alpha))

oof_gb = np.load(BANK_DIR / "oof_gb_bag10.npy")
oof_ohk = np.load(BANK_DIR / "oof_gb_ohk.npy")
d.append(rl_asym_fixed((rankdata(oof_gb)-0.5)/n_train, alpha) - rl_asym_fixed((rankdata(oof_ohk)-0.5)/n_train, alpha))

oof_l3 = np.load(BANK_DIR / "oof_lgb_diglead_l3.npy")
oof_l4 = np.load(BANK_DIR / "oof_lgb_diglead_l4.npy")
d.append(rl_asym_fixed((rankdata(oof_l3)-0.5)/n_train, alpha) - rl_asym_fixed((rankdata(oof_l4)-0.5)/n_train, alpha))

oof_bpe = np.load(WENI_DIR / "oof_weni_realmlp_bpe_v2.npy")
d.append(rl_asym_fixed((rankdata(oof_bpe)-0.5)/n_train, alpha) - z_apex)

oof_stealth = np.load(EXP9_DIR / "oof_stealth_specialist.npy")
d.append(rl_asym_fixed((rankdata(oof_stealth)-0.5)/n_train, alpha) - z_apex)

oof_pseudo = np.load(EXP12_DIR / "oof_pseudo_lgb.npy")
d.append(rl_asym_fixed((rankdata(oof_pseudo)-0.5)/n_train, alpha) - z_apex)

oof_v3 = np.load(REALMLP_DIR / "oof_realmlp_v3.npy")
d.append(rl_asym_fixed((rankdata(oof_v3)-0.5)/n_train, alpha) - z_apex)

oof_exp14_delta = np.load(EXP14_DIR / "oof_exp14_specialist_delta.npy")
d.append(oof_exp14_delta - float(np.median(oof_exp14_delta)))

oof_cb = np.load(CATBOOST_DIR / "oof_catboost_gpu_v2.npy")
d.append(rl_asym_fixed((rankdata(oof_cb)-0.5)/n_train, alpha) - z_apex)

df_yk = pd.read_csv(YK_DIR / "oof_preds.csv")
d.append(rl_asym_fixed((rankdata(df_yk["is_fraud"].values)-0.5)/n_train, alpha) - z_apex)

oof_exp7 = np.load(EXP7_DIR / "oof_exp7_neural.npy")
d.append(rl_asym_fixed((rankdata(oof_exp7)-0.5)/n_train, alpha) - z_apex)

oof_gbe = np.load(BANK_DIR / "oof_gbe_bag3.npy")
oof_gbx = np.load(BANK_DIR / "oof_gbx_bag5.npy")
d.append(rl_asym_fixed((rankdata(oof_gbe)-0.5)/n_train, alpha) - rl_asym_fixed((rankdata(oof_gbx)-0.5)/n_train, alpha))

b_df = pd.read_csv(BIZZI_DIR / "oof.csv")
r_bizzi_lgb4 = (rankdata(b_df["lgb4"].values) - 0.5) / n_train
r_bizzi_xgb2 = (rankdata(b_df["xgb2"].values) - 0.5) / n_train
r_bizzi_glmboost = (rankdata(b_df["glmboost"].values) - 0.5) / n_train
d.append(rl_asym_fixed(r_bizzi_lgb4, alpha) - z_apex)
d.append(rl_asym_fixed(r_bizzi_xgb2, alpha) - z_apex)

oof_tabm_pwl = np.load(TABM_V3_DIR / "oof_tabm_pwl_v3.npy")
r_tabm_pwl = (rankdata(oof_tabm_pwl) - 0.5) / n_train
d.append(rl_asym_fixed(r_tabm_pwl, alpha) - z_apex)

# V17 contrasts:
d.append(rl_asym_fixed(r_bizzi_glmboost, alpha) - rl_asym_fixed(r_bizzi_xgb2, alpha))
d.append(rl_asym_fixed(r_tabm_pwl, alpha) - rl_asym_fixed(r_bizzi_lgb4, alpha))

# Base 18D delta and gated prediction
delta_18d = sum(w * vec for w, vec in zip(w18, d))
gate = 1.0 / (1.0 + np.exp(-k * (r_apex - r0)))
z_base = z_apex + gate * delta_18d

# Load ZALL_21 mask
zall21_mask = np.load(EXP_DIR / "zall_21_train_mask.npy")
base_auc = roc_auc_score(y, apply_manifold((rankdata(z_base)-0.5)/n_train, zall21_mask))
print(f"Base 18D Shield V17 + ZALL_21 CV: {base_auc:.6f}")

# Define candidate vectors
candidates = {}

# 1. EBM (Explainable Boosting Machine - Generalized Additive Model)
oof_ebm_i25 = np.load(BANK_DIR / "oof_ebm_i25_bag4.npy")
r_ebm_i25 = (rankdata(oof_ebm_i25) - 0.5) / n_train
candidates["EBM_i25_Bag4_vs_Apex"] = rl_asym_fixed(r_ebm_i25, alpha) - z_apex

oof_ebm_dig = np.load(BANK_DIR / "oof_ebm_dig_bag.npy")
r_ebm_dig = (rankdata(oof_ebm_dig) - 0.5) / n_train
candidates["EBM_Dig_Bag_vs_Apex"] = rl_asym_fixed(r_ebm_dig, alpha) - z_apex

# Contrast: GAM vs Gradient Boosting
candidates["EBM_vs_GB_Bag10"] = rl_asym_fixed(r_ebm_i25, alpha) - rl_asym_fixed((rankdata(oof_gb)-0.5)/n_train, alpha)

# 2. Neural GBN (Gated Bagged Network)
oof_gbn_512 = np.load(BANK_DIR / "oof_gbn_bag5_w512.npy")
r_gbn_512 = (rankdata(oof_gbn_512) - 0.5) / n_train
candidates["Neural_GBN_w512_vs_Apex"] = rl_asym_fixed(r_gbn_512, alpha) - z_apex
candidates["Neural_GBN_vs_GB_Bag10"] = rl_asym_fixed(r_gbn_512, alpha) - rl_asym_fixed((rankdata(oof_gb)-0.5)/n_train, alpha)

# 3. Weni BPE Pack
oof_weni_tabm_bpe = np.load(WENI_DIR / "oof_weni_tabm_bpe.npy")
r_weni_tabm_bpe = (rankdata(oof_weni_tabm_bpe) - 0.5) / n_train
candidates["Weni_TabM_BPE_vs_Apex"] = rl_asym_fixed(r_weni_tabm_bpe, alpha) - z_apex
candidates["Weni_TabM_BPE_vs_TabM_PWL"] = rl_asym_fixed(r_weni_tabm_bpe, alpha) - rl_asym_fixed(r_tabm_pwl, alpha)

oof_weni_cat5 = np.load(WENI_DIR / "oof_weni_bpe_cat_d5.npy")
r_weni_cat5 = (rankdata(oof_weni_cat5) - 0.5) / n_train
candidates["Weni_Cat_D5_vs_Apex"] = rl_asym_fixed(r_weni_cat5, alpha) - z_apex
candidates["Weni_Cat_D5_vs_CatBoost_GPU"] = rl_asym_fixed(r_weni_cat5, alpha) - rl_asym_fixed((rankdata(oof_cb)-0.5)/n_train, alpha)

oof_weni_lgb = np.load(WENI_DIR / "oof_weni_bpe_lgb_l4.npy")
r_weni_lgb = (rankdata(oof_weni_lgb) - 0.5) / n_train
candidates["Weni_LGB_L4_vs_Apex"] = rl_asym_fixed(r_weni_lgb, alpha) - z_apex

# 4. TabPFN Foundation Tabular
if (TABPFN_DIR / "pair_oof_tabpfn_100k.csv").exists():
    tp_df = pd.read_csv(TABPFN_DIR / "pair_oof_tabpfn_100k.csv")
    r_tp = (rankdata(tp_df["is_fraud"].values) - 0.5) / n_train
    candidates["TabPFN_100k_vs_Apex"] = rl_asym_fixed(r_tp, alpha) - z_apex
    candidates["TabPFN_100k_vs_GB_Bag10"] = rl_asym_fixed(r_tp, alpha) - rl_asym_fixed((rankdata(oof_gb)-0.5)/n_train, alpha)

# 5. RealMLP Digit Tokenized
oof_realmlp_dig = np.load(BANK_DIR / "oof_realmlp_dig.npy")
r_realmlp_dig = (rankdata(oof_realmlp_dig) - 0.5) / n_train
candidates["RealMLP_Dig_vs_Apex"] = rl_asym_fixed(r_realmlp_dig, alpha) - z_apex
candidates["RealMLP_Dig_vs_Bizzi_XGB2"] = rl_asym_fixed(r_realmlp_dig, alpha) - rl_asym_fixed(r_bizzi_xgb2, alpha)

# 6. Bizziberri Second Seed & GLM
if "glmboost_s1" in b_df.columns:
    r_glmboost_s1 = (rankdata(b_df["glmboost_s1"].values) - 0.5) / n_train
    candidates["Bizzi_GLMBoost_S1_vs_XGB2"] = rl_asym_fixed(r_glmboost_s1, alpha) - rl_asym_fixed(r_bizzi_xgb2, alpha)

if "glm" in b_df.columns:
    r_bizzi_glm = (rankdata(b_df["glm"].values) - 0.5) / n_train
    candidates["Bizzi_GLM_vs_XGB2"] = rl_asym_fixed(r_bizzi_glm, alpha) - rl_asym_fixed(r_bizzi_xgb2, alpha)
    candidates["Bizzi_GLM_vs_Apex"] = rl_asym_fixed(r_bizzi_glm, alpha) - z_apex

# 7. XGBoost Tokenized/Engineered
oof_xgb_dig = np.load(BANK_DIR / "oof_xgb_dig_d2.npy")
r_xgb_dig = (rankdata(oof_xgb_dig) - 0.5) / n_train
candidates["XGB_Dig_vs_Apex"] = rl_asym_fixed(r_xgb_dig, alpha) - z_apex
candidates["XGB_Dig_vs_Bizzi_XGB2"] = rl_asym_fixed(r_xgb_dig, alpha) - rl_asym_fixed(r_bizzi_xgb2, alpha)

oof_lgb_diglead_l2 = np.load(BANK_DIR / "oof_lgb_diglead_l2.npy")
r_lgb_l2 = (rankdata(oof_lgb_diglead_l2) - 0.5) / n_train
candidates["LGB_Diglead_L2_vs_L4"] = rl_asym_fixed(r_lgb_l2, alpha) - rl_asym_fixed((rankdata(oof_l4)-0.5)/n_train, alpha)

print(f"\n--- Testing {len(candidates)} Candidate Directional Vectors on top of 18D Shield V17 ---")
results = []
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, d_cand in candidates.items():
    best_lift = -999.0
    best_w = 0.0
    best_r = None
    
    weights = np.linspace(-0.05, 0.05, 41)
    for weight in weights:
        if abs(weight) < 1e-4:
            continue
        z_cand = z_base + gate * (weight * d_cand)
        r_cand = apply_manifold((rankdata(z_cand) - 0.5) / n_train, zall21_mask)
        cand_auc = roc_auc_score(y, r_cand)
        lift = (cand_auc - base_auc) * 1e5
        if lift > best_lift:
            best_lift = lift
            best_w = weight
            best_r = r_cand

    fold_aucs = [roc_auc_score(y[va], best_r[va]) for _, va in skf.split(train, y)]
    mean_fold = np.mean(fold_aucs)
    pr = average_precision_score(y, best_r)
    
    results.append({
        "name": name,
        "best_w": float(best_w),
        "lift_pts": float(best_lift),
        "new_auc": float(base_auc + best_lift * 1e-5),
        "mean_fold": float(mean_fold),
        "pr_auc": float(pr)
    })
    
    flag = "🚀 WINNER" if best_lift > 0.05 else ("✅ POSITIVE" if best_lift > 0 else "❌ NEGATIVE")
    print(f"{flag:10s} | {name:38s} | w: {best_w:+.4f} | Lift: {best_lift:+.2f} pts | AUC: {base_auc + best_lift*1e-5:.6f} | Mean Fold: {mean_fold:.6f} | PR: {pr:.6f}")

results.sort(key=lambda x: x["lift_pts"], reverse=True)

print("\n" + "=" * 80)
print("🏆 TOP CANDIDATE BASIS VECTORS FOR V18:")
for i, r in enumerate(results):
    print(f"  {i+1:2d}. {r['name']:38s} | w={r['best_w']:+.4f} | Lift={r['lift_pts']:+.2f} pts | AUC={r['new_auc']:.6f} | Mean Fold={r['mean_fold']:.6f} | PR={r['pr_auc']:.6f}")
print("=" * 80)

with open(EXP_DIR / "candidate_basis_v18_screening.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"Screening complete in {time.time()-t0:.1f}s. Saved to candidate_basis_v18_screening.json")
