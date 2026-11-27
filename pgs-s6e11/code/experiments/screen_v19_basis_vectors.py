#!/usr/bin/env python3
"""
Comprehensive Candidate Basis Vector & Interaction Screening for Shield V19.
Baseline: 22D Basis (Shield V18) + ZALL_21 Manifold = 0.953109 CV.
Evaluates:
  1. Second-order non-linear interaction terms (e.g. d19 * d20, d17 * d18, d18 * d19)
  2. TabPFN Tuned Ensembles (TabPFN v4 lgb, TabPFN v4 xgb, TabPFN v6 gb_lgb, TabPFN v6 glm10)
  3. Bagged Deep Variants (Bank lgb_dig_s100_bag5, lgb_diglead_l3_bag, gbc_bag3, gbr_bag3)
  4. RealMLP Categorical & Target-Encoded Variants (realmlp_allcat, realmlp_te, realmlp_rawdig)
  5. XGBoost Depth & Target-Encoded Variants (xgb_raw_d3, xgb_te_d2)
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
print("🔍 LAUNCHING SHIELD V19 CANDIDATE BASIS & INTERACTION SCREENING ENGINE")
print("=" * 80)

train = pd.read_csv(DATA_DIR / "train.csv")
y = train["is_fraud"].values.astype(int)
n_train = len(y)

# Load Shield V18 params
with open(EXP_DIR / "shield_v18_params.json", "r") as f:
    params = json.load(f)

w22 = np.array(params["weights"])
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

# Reconstruct 22D base vectors
print("Reconstructing 22D Shield V18 base engine...")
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

# V18 additions:
oof_lgb_l2 = np.load(BANK_DIR / "oof_lgb_diglead_l2.npy")
r_lgb_l2 = (rankdata(oof_lgb_l2) - 0.5) / n_train
d.append(rl_asym_fixed(r_lgb_l2, alpha) - rl_asym_fixed((rankdata(oof_l4)-0.5)/n_train, alpha))

oof_weni_tabm = np.load(WENI_DIR / "oof_weni_tabm_bpe.npy")
r_weni_tabm = (rankdata(oof_weni_tabm) - 0.5) / n_train
d.append(rl_asym_fixed(r_weni_tabm, alpha) - rl_asym_fixed(r_tabm_pwl, alpha))

oof_ebm_dig = np.load(BANK_DIR / "oof_ebm_dig_bag.npy")
r_ebm_dig = (rankdata(oof_ebm_dig) - 0.5) / n_train
d.append(rl_asym_fixed(r_ebm_dig, alpha) - z_apex)

oof_realmlp_dig = np.load(BANK_DIR / "oof_realmlp_dig.npy")
r_realmlp_dig = (rankdata(oof_realmlp_dig) - 0.5) / n_train
d.append(rl_asym_fixed(r_realmlp_dig, alpha) - z_apex)

# Base 22D delta and gated prediction
delta_22d = sum(w * vec for w, vec in zip(w22, d))
gate = 1.0 / (1.0 + np.exp(-k * (r_apex - r0)))
z_base = z_apex + gate * delta_22d

# Load ZALL_21 mask
zall21_mask = np.load(EXP_DIR / "zall_21_train_mask.npy")
base_auc = roc_auc_score(y, apply_manifold((rankdata(z_base)-0.5)/n_train, zall21_mask))
print(f"Base 22D Shield V18 + ZALL_21 CV: {base_auc:.6f}")

candidates = {}

# 1. Non-Linear Interaction Terms among dominant contrast vectors
d17_vec = d[16] # Bizzi GLMBoost - XGB2
d18_vec = d[17] # TabM PWL - Bizzi LGB4
d19_vec = d[18] # LGB L2 - LGB L4
d20_vec = d[19] # Weni TabM - TabM PWL
d21_vec = d[20] # EBM Dig - Apex

candidates["Interaction_d19_x_d20"] = (d19_vec * d20_vec) / np.std(d19_vec * d20_vec)
candidates["Interaction_d17_x_d18"] = (d17_vec * d18_vec) / np.std(d17_vec * d18_vec)
candidates["Interaction_d18_x_d19"] = (d18_vec * d19_vec) / np.std(d18_vec * d19_vec)
candidates["Interaction_d19_x_d21"] = (d19_vec * d21_vec) / np.std(d19_vec * d21_vec)
candidates["Interaction_d20_x_d21"] = (d20_vec * d21_vec) / np.std(d20_vec * d21_vec)

# 2. TabPFN Tuned Models
for stem in ["v4_lgb_tuned", "v4_xgb_tuned", "v6_gb_lgb", "v6_glm10"]:
    p_oof = TABPFN_DIR / f"pair_oof_{stem}.csv"
    if p_oof.exists():
        r_p = (rankdata(pd.read_csv(p_oof).iloc[:, -1].values) - 0.5) / n_train
        candidates[f"TabPFN_{stem}_vs_Apex"] = rl_asym_fixed(r_p, alpha) - z_apex

# 3. Bagged Deep Variants
for stem in ["lgb_dig_s100_bag5", "lgb_diglead_l3_bag", "gbc_bag3", "gbr_bag3"]:
    p_oof = BANK_DIR / f"oof_{stem}.npy"
    if p_oof.exists():
        r_p = (rankdata(np.load(p_oof)) - 0.5) / n_train
        candidates[f"Bank_{stem}_vs_Apex"] = rl_asym_fixed(r_p, alpha) - z_apex

# 4. RealMLP Categorical & Target-Encoded
for stem in ["realmlp_allcat", "realmlp_te", "realmlp_rawdig"]:
    p_oof = BANK_DIR / f"oof_{stem}.npy"
    if p_oof.exists():
        r_p = (rankdata(np.load(p_oof)) - 0.5) / n_train
        candidates[f"Bank_{stem}_vs_Apex"] = rl_asym_fixed(r_p, alpha) - z_apex

# 5. XGBoost Variants
for stem in ["xgb_raw_d3", "xgb_te_d2"]:
    p_oof = BANK_DIR / f"oof_{stem}.npy"
    if p_oof.exists():
        r_p = (rankdata(np.load(p_oof)) - 0.5) / n_train
        candidates[f"Bank_{stem}_vs_Apex"] = rl_asym_fixed(r_p, alpha) - z_apex

print(f"\n--- Testing {len(candidates)} Candidate Directional & Interaction Vectors on top of 22D Shield V18 ---")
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
print("🏆 TOP CANDIDATE BASIS & INTERACTION VECTORS FOR V19:")
for i, r in enumerate(results):
    print(f"  {i+1:2d}. {r['name']:38s} | w={r['best_w']:+.4f} | Lift={r['lift_pts']:+.2f} pts | AUC={r['new_auc']:.6f} | Mean Fold={r['mean_fold']:.6f} | PR={r['pr_auc']:.6f}")
print("=" * 80)

with open(EXP_DIR / "candidate_basis_v19_screening.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"Screening complete in {time.time()-t0:.1f}s. Saved to candidate_basis_v19_screening.json")
