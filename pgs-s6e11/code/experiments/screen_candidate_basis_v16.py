#!/usr/bin/env python3
"""
Screening Candidate Vectors for 14D/15D Shield V16 Basis under ZALL_20 Manifold.
Baseline: 13D Basis + ZALL_20 Manifold = 0.953045 CV (Mean Fold: 0.953040).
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
print("🔍 SCREENING CANDIDATE BASIS VECTORS FOR SHIELD V16 UNDER ZALL_20")
print("=" * 80)

train = pd.read_csv(DATA_DIR / "train.csv")
y = train["is_fraud"].values.astype(int)
n_train = len(y)

# Load Shield V15 params
with open(EXP_DIR / "shield_v15_params.json", "r") as f:
    params = json.load(f)

w13 = np.array(params["weights"])
alpha = params["alpha"]
r0 = params["r0"]
k = params["k"]

def rl_asym_fixed(r: np.ndarray, alpha: float) -> np.ndarray:
    r_scaled = r ** alpha
    r_scaled = np.clip(r_scaled, 1e-7, 1.0 - 1e-7)
    return np.log(r_scaled / (1.0 - r_scaled))

def apply_manifold(preds: np.ndarray, mask: np.ndarray) -> np.ndarray:
    n_total = len(preds)
    n_zero = mask.sum()
    r = np.zeros(n_total, dtype=np.float64)
    r[mask] = (rankdata(preds[mask]) - 0.5) / n_total
    r[~mask] = (n_zero + rankdata(preds[~mask]) - 0.5) / n_total
    return r

# Recompute uncalibrated Shield V15
print("Reconstructing 13D base vectors...")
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

# Base 13D delta
delta_13d = sum(w * vec for w, vec in zip(w13, d))
gate = 1.0 / (1.0 + np.exp(-k * (r_apex - r0)))
z_base = z_apex + gate * delta_13d

# Load ZALL_20 mask
zall20_mask = np.load(EXP_DIR / "zall_20_train_mask.npy")
base_auc = roc_auc_score(y, apply_manifold((rankdata(z_base)-0.5)/n_train, zall20_mask))
print(f"Base 13D + ZALL_20 CV: {base_auc:.6f} | Accounts: {zall20_mask.sum():,} ({zall20_mask.mean():.2%})")

# Define Candidates to Screen
candidates = {}

# C1: TabM PWL V3
if (TABM_V3_DIR / "oof_tabm_pwl_v3.npy").exists():
    oof_pwl = np.load(TABM_V3_DIR / "oof_tabm_pwl_v3.npy")
    r_pwl = (rankdata(oof_pwl) - 0.5) / n_train
    candidates["TabM_PWL_V3_vs_Apex"] = rl_asym_fixed(r_pwl, alpha) - z_apex
    candidates["TabM_PWL_V3_vs_TabM_GPU"] = rl_asym_fixed(r_pwl, alpha) - rl_asym_fixed((rankdata(oof_tabm)-0.5)/n_train, alpha)

# C2: Bizziberri GLMBoost
if (BIZZI_DIR / "oof.csv").exists():
    b_df = pd.read_csv(BIZZI_DIR / "oof.csv")
    for col in ["glmboost", "glmboost_s1", "lgb4", "xgb2", "glm"]:
        if col in b_df.columns:
            r_col = (rankdata(b_df[col].values) - 0.5) / n_train
            candidates[f"Bizzi_{col}_vs_Apex"] = rl_asym_fixed(r_col, alpha) - z_apex

# C3: TabPFN
if (TABPFN_DIR / "pair_oof_tabpfn_100k.csv").exists():
    tp_df = pd.read_csv(TABPFN_DIR / "pair_oof_tabpfn_100k.csv")
    r_tp = (rankdata(tp_df["is_fraud"].values) - 0.5) / n_train
    candidates["TabPFN_100k_vs_Apex"] = rl_asym_fixed(r_tp, alpha) - z_apex

# C4: Selected OOF Bank models
bank_models = [
    "oof_xgb_raw_d3.npy",
    "oof_xgb_dig_d2.npy",
    "oof_xgb_te_d2.npy",
    "oof_realmlp_dig.npy",
    "oof_realmlp_te.npy",
    "oof_realmlp_allcat.npy",
    "oof_lgb_raw_l4.npy",
    "oof_lgb_dk_l4.npy",
    "oof_ebm_i25_bag4.npy",
    "oof_lgb_dig_s100_l3_bag.npy",
    "oof_glm_dl_s50_bag.npy",
]

for b_name in bank_models:
    b_path = BANK_DIR / b_name
    if b_path.exists():
        oof_b = np.load(b_path)
        r_b = (rankdata(oof_b) - 0.5) / n_train
        candidates[f"Bank__{b_name.replace('oof_', '').replace('.npy', '')}_vs_Apex"] = rl_asym_fixed(r_b, alpha) - z_apex

print(f"\n--- Testing {len(candidates)} Candidate Directional Vectors ---")
results = []
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, d_cand in candidates.items():
    best_lift = -999.0
    best_w = 0.0
    best_r = None
    
    # 1D line-search over weights
    weights = np.linspace(-0.06, 0.06, 49)
    for weight in weights:
        if abs(weight) < 1e-4:
            continue
        z_cand = z_base + gate * (weight * d_cand)
        r_cand = apply_manifold((rankdata(z_cand) - 0.5) / n_train, zall20_mask)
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
        "best_w": best_w,
        "lift_pts": best_lift,
        "new_auc": base_auc + best_lift * 1e-5,
        "mean_fold": mean_fold,
        "pr_auc": pr
    })
    
    flag = "🚀 WINNER" if best_lift > 0.1 else ("✅ POSITIVE" if best_lift > 0 else "❌ NEGATIVE")
    print(f"{flag:10s} | {name:40s} | w: {best_w:+.4f} | Lift: {best_lift:+.2f} pts | AUC: {base_auc + best_lift*1e-5:.6f} | Mean Fold: {mean_fold:.6f}")

results.sort(key=lambda x: x["lift_pts"], reverse=True)

print("\n" + "=" * 80)
print("🏆 TOP 10 CANDIDATE BASIS VECTORS:")
for i, r in enumerate(results[:10]):
    print(f"  {i+1:2d}. {r['name']:40s} | w={r['best_w']:+.4f} | Lift={r['lift_pts']:+.2f} pts | AUC={r['new_auc']:.6f} | Mean Fold={r['mean_fold']:.6f} | PR={r['pr_auc']:.6f}")
print("=" * 80)

# Save screening results to JSON
with open(EXP_DIR / "candidate_basis_v16_screening.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"Screening complete in {time.time()-t0:.1f}s. Saved to candidate_basis_v16_screening.json")
