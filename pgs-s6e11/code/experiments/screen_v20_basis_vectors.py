#!/usr/bin/env python3
"""
Ultra-Fast Candidate Basis Vector & Interaction Screening for Shield V20.
Baseline: 26D Basis (Shield V19) + ZALL_22 Manifold = 0.953184 CV.

Evaluates:
  1. MegaYak Language Model & Target-Encoded GBDT/GLM representations:
     - GPT-2 Language Model (megayak_lm/lm_oof.npy)
     - CatBoost GLM Booster vs XGBoost GLM Booster (megayak_digit)
     - 20-Digit Target-Encoded LightGBM (megayak_digit)
     - GLM Count Model (megayak_digit)
  2. TabPFN Tuned & Deep Ensembles:
     - TabPFN v6 gb_lgb
     - TabPFN v6 glm10
     - TabPFN v4 xgb_tuned
     - TabPFN v4 cat_tuned
  3. Novel High-Order Cross-Paradigm Covariance Interactions:
     - Interaction d20 x d21 (Weni TabM x EBM Dig)
     - Interaction d25 x d26 (RealMLP RawDig x TabPFN V4 LGB)
     - Interaction d1 x d26 (First-Party TabM x TabPFN V4 LGB)
     - Interaction d2 x d25 (ResNet Entity x RealMLP RawDig)
     - Interaction d17 x d26 (Bizzi GLMBoost x TabPFN V4 LGB)
     - Interaction d19 x d26 (LGB Diglead x TabPFN V4 LGB)
     - Interaction d23 x d24 (Covariance of V19 interactions)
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
print("🔍 LAUNCHING ULTRA-FAST SHIELD V20 CANDIDATE BASIS & INTERACTION SCREENING", flush=True)
print("=" * 80, flush=True)

train = pd.read_csv(DATA_DIR / "train.csv")
y = train["is_fraud"].values.astype(int)
n_train = len(y)

# Load Shield V19 params
with open(EXP_DIR / "shield_v19_params.json", "r") as f:
    params = json.load(f)

w26 = np.array(params["weights"])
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

# Reconstruct 26D base vectors
print("Reconstructing 26D Shield V19 base engine...", flush=True)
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

# V19 additions:
d17_vec = d[16]
d18_vec = d[17]
d19_vec = d[18]
d20_vec = d[19]
d21_vec = d[20]

inter_17_18 = (d17_vec * d18_vec) / np.std(d17_vec * d18_vec)
inter_18_19 = (d18_vec * d19_vec) / np.std(d18_vec * d19_vec)
d.append(inter_17_18)
d.append(inter_18_19)

oof_realmlp_rawdig = np.load(BANK_DIR / "oof_realmlp_rawdig.npy")
r_realmlp_rawdig = (rankdata(oof_realmlp_rawdig) - 0.5) / n_train
d.append(rl_asym_fixed(r_realmlp_rawdig, alpha) - z_apex)

tabpfn_df = pd.read_csv(TABPFN_DIR / "pair_oof_v4_lgb_tuned.csv")
r_tabpfn_v4_lgb = (rankdata(tabpfn_df["is_fraud"].values) - 0.5) / n_train
d.append(rl_asym_fixed(r_tabpfn_v4_lgb, alpha) - z_apex)

print(f"Constructed all {len(d)} base dimensions for Shield V19.", flush=True)

# Base 26D delta and gated prediction
delta_26d = sum(w * vec for w, vec in zip(w26, d))
gate = 1.0 / (1.0 + np.exp(-k * (r_apex - r0)))
z_base = z_apex + gate * delta_26d

# Load ZALL_22 mask
zall22_mask = np.load(EXP_DIR / "zall_22_train_mask.npy")
base_auc = roc_auc_score(y, apply_manifold((rankdata(z_base)-0.5)/n_train, zall22_mask))
print(f"Base 26D Shield V19 + ZALL_22 CV: {base_auc:.6f}", flush=True)

candidates = {}

# 1. MegaYak Language Model & GBDT Models
print("Loading MegaYak candidate representations...", flush=True)
oof_megayak_lm = np.load(MEGAYAK_LM_DIR / "lm_oof.npy")
candidates["MegaYak_GPT2_LM_vs_Apex"] = rl_asym_fixed((rankdata(oof_megayak_lm)-0.5)/n_train, alpha) - z_apex

oof_my_c = np.load(MEGAYAK_DIG_DIR / "oof_glm_boost_c.npy")
oof_my_xgb = np.load(MEGAYAK_DIG_DIR / "oof_glm_boost_xgb.npy")
candidates["MegaYak_CatBoost_vs_XGB_GLM"] = rl_asym_fixed((rankdata(oof_my_c)-0.5)/n_train, alpha) - rl_asym_fixed((rankdata(oof_my_xgb)-0.5)/n_train, alpha)

oof_my_te20 = np.load(MEGAYAK_DIG_DIR / "oof_lgb_te20.npy")
candidates["MegaYak_LGB_TE20_vs_Apex"] = rl_asym_fixed((rankdata(oof_my_te20)-0.5)/n_train, alpha) - z_apex

oof_my_cnt = np.load(MEGAYAK_DIG_DIR / "oof_glm_cnt.npy")
candidates["MegaYak_GLM_Cnt_vs_Apex"] = rl_asym_fixed((rankdata(oof_my_cnt)-0.5)/n_train, alpha) - z_apex

# 2. TabPFN Tuned & Deep Ensembles
print("Loading TabPFN candidate models...", flush=True)
tabpfn_v6_gb_lgb = pd.read_csv(TABPFN_DIR / "pair_oof_v6_gb_lgb.csv")["is_fraud"].values
candidates["TabPFN_v6_gb_lgb_vs_Apex"] = rl_asym_fixed((rankdata(tabpfn_v6_gb_lgb)-0.5)/n_train, alpha) - z_apex

tabpfn_v6_glm10 = pd.read_csv(TABPFN_DIR / "pair_oof_v6_glm10.csv")["is_fraud"].values
candidates["TabPFN_v6_glm10_vs_Apex"] = rl_asym_fixed((rankdata(tabpfn_v6_glm10)-0.5)/n_train, alpha) - z_apex

tabpfn_v4_xgb = pd.read_csv(TABPFN_DIR / "pair_oof_v4_xgb_tuned.csv")["is_fraud"].values
candidates["TabPFN_v4_xgb_tuned_vs_Apex"] = rl_asym_fixed((rankdata(tabpfn_v4_xgb)-0.5)/n_train, alpha) - z_apex

tabpfn_v4_cat = pd.read_csv(TABPFN_DIR / "pair_oof_v4_cat_tuned.csv")["is_fraud"].values
candidates["TabPFN_v4_cat_tuned_vs_Apex"] = rl_asym_fixed((rankdata(tabpfn_v4_cat)-0.5)/n_train, alpha) - z_apex

# 3. Novel High-Order Cross-Paradigm Covariance Interactions
print("Constructing High-Order Covariance Interactions...", flush=True)
d25_vec = d[24] # RealMLP RawDig - Apex
d26_vec = d[25] # TabPFN V4 LGB - Apex
d1_vec = d[0]   # TabM - Dual Neural
d2_vec = d[1]   # ResNet - FT-Transformer
d23_vec = d[22] # inter 17 x 18
d24_vec = d[23] # inter 18 x 19

candidates["Interaction_d20_x_d21"] = (d20_vec * d21_vec) / np.std(d20_vec * d21_vec)
candidates["Interaction_d25_x_d26"] = (d25_vec * d26_vec) / np.std(d25_vec * d26_vec)
candidates["Interaction_d1_x_d26"] = (d1_vec * d26_vec) / np.std(d1_vec * d26_vec)
candidates["Interaction_d2_x_d25"] = (d2_vec * d25_vec) / np.std(d2_vec * d25_vec)
candidates["Interaction_d17_x_d26"] = (d17_vec * d26_vec) / np.std(d17_vec * d26_vec)
candidates["Interaction_d19_x_d26"] = (d19_vec * d26_vec) / np.std(d19_vec * d26_vec)
candidates["Interaction_d23_x_d24"] = (d23_vec * d24_vec) / np.std(d23_vec * d24_vec)

print(f"\nTotal candidate vectors assembled: {len(candidates)}", flush=True)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results = []
weights_to_test = [-0.05, -0.035, -0.02, -0.01, 0.01, 0.02, 0.035, 0.05]

print("\n--- Screening Each Candidate Vector (Fast 8-Point Line Search) ---", flush=True)
for name, vec in candidates.items():
    best_w = 0.0
    best_auc = base_auc
    
    for w in weights_to_test:
        z_cand = z_base + gate * (w * vec)
        pred_cand = (rankdata(z_cand) - 0.5) / n_train
        auc = roc_auc_score(y, apply_manifold(pred_cand, zall22_mask))
        if auc > best_auc:
            best_auc = auc
            best_w = w
            
    lift = (best_auc - base_auc) * 1e5
    
    # Evaluate 5-fold fold mean and PR on best
    z_best = z_base + gate * (best_w * vec)
    pred_best = apply_manifold((rankdata(z_best) - 0.5) / n_train, zall22_mask)
    fold_aucs = [roc_auc_score(y[va], pred_best[va]) for _, va in skf.split(train, y)]
    mean_fold = np.mean(fold_aucs)
    pr_auc = average_precision_score(y, pred_best)
    
    status = "🌟 POSITIVE LIFT" if lift > 0.05 else ("⚪ NEUTRAL" if lift > -0.01 else "❌ NEGATIVE")
    print(f"  {status:18s} | {name:32s} | Best w: {best_w:+7.4f} | Lift: {lift:+6.2f} pts | AUC: {best_auc:.6f} | Mean Fold: {mean_fold:.6f}", flush=True)
    
    results.append({
        "name": name,
        "best_w": float(best_w),
        "lift_pts": float(lift),
        "new_auc": float(best_auc),
        "mean_fold": float(mean_fold),
        "pr_auc": float(pr_auc)
    })

# Sort by lift descending
results.sort(key=lambda x: x["lift_pts"], reverse=True)

out_file = EXP_DIR / "candidate_basis_v20_screening.json"
with open(out_file, "w") as f:
    json.dump(results, f, indent=2)

print("\n" + "=" * 80, flush=True)
print(f"🏆 SCREENING COMPLETE (elapsed {time.time()-t0:.1f}s). Saved results to: {out_file}", flush=True)
print("Top candidates by positive lift:", flush=True)
for r in results[:6]:
    print(f"  + {r['name']:32s} | Lift: {r['lift_pts']:+6.2f} pts | Best w: {r['best_w']:+7.4f} | AUC: {r['new_auc']:.6f}", flush=True)
print("=" * 80, flush=True)
