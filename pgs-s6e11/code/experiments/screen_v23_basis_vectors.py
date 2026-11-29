#!/usr/bin/env python3
"""
================================================================================
Ultra-Fast Candidate Basis Vector & Interaction Screening for Shield V23.
Baseline: 40D Basis (Shield V22) + Gold-Standard ZALL_21 Manifold = 0.953306 CV.
================================================================================
Screening Novel External Signals & Higher-Order Covariances:
  1. Geometric Support Distance (linear, tanh-scaled, inverted)
  2. Interaction: Support Distance x Monya LM Stack
  3. Interaction: Support Distance x First-Party TabM
  4. Interaction: Support Distance x TabPFN V4 LGB
  5. Interaction: Support Distance x Davut Kursun XGB
  6. Interaction: Support Distance x EBM Digit
  7. Calibrated Ensemble OOF vs Apex (from n30_oof.csv)
  8. Interaction: Calibrated OOF x TabPFN V4 LGB
  9. Interaction: Monya LM x TabPFN V4 LGB
  10. Nonlinear Bounded Support Gate: tanh(dist/5) * d_lm
  11. Nonlinear Bounded Support Disagreement: tanh(dist/5) * (d_xgb - d_lm)
  12. MegaYak GPT-2 Language Model OOF vs Apex
  13. Weni BPE CatBoost Depth-3 OOF vs Apex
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
AREEB_DIR = ROOT_DIR / "external_models/areebbb_095794"
AREEB99_DIR = ROOT_DIR / "external_models/areebbb_095799"
PINNED_DIR = ROOT_DIR / "external_models/pinned_inputs"

t0 = time.time()
print("=" * 80, flush=True)
print("🔍 LAUNCHING ULTRA-FAST SHIELD V23 BASIS & GEOMETRIC SCREENING (ZALL_21)", flush=True)
print("=" * 80, flush=True)

train = pd.read_csv(DATA_DIR / "train.csv")
y = train["is_fraud"].values.astype(int)
n_train = len(y)

# Load Gold-Standard ZALL_21 mask
zall21_mask = np.load(EXP_DIR / "zall_21_train_mask.npy")
print(f"ZALL_21 Manifold Active: {zall21_mask.sum():,} ({zall21_mask.mean():.2%}) | Frauds: {y[zall21_mask].sum()}", flush=True)

# Load Shield V22 parameters
with open(EXP_DIR / "shield_v22_params.json", "r") as f:
    p22 = json.load(f)

w22 = np.array(p22["weights"])
alpha = p22["alpha"]
r0 = p22["r0"]
k = p22["k"]
print(f"Loaded Shield V22 Baseline: alpha={alpha:.4f}, r0={r0:.4f}, k={k:.4f}, n_weights={len(w22)}", flush=True)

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

# Reconstruct 40D base vectors
print("Reconstructing 40D Shield V22 base engine...", flush=True)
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

d31_raw = d3 * d26
d31 = d31_raw / (np.std(d31_raw) + 1e-7)
d.append(d31)

d32_raw = d5 * d21
d32 = d32_raw / (np.std(d32_raw) + 1e-7)
d.append(d32)

d33_raw = d26 * d2
d33 = d33_raw / (np.std(d33_raw) + 1e-7)
d.append(d33)

d34_raw = np.tanh(d1) * d26
d34 = d34_raw / (np.std(d34_raw) + 1e-7)
d.append(d34)

d35_raw = np.maximum(0, d27) - np.maximum(0, -d28)
d35 = d35_raw / (np.std(d35_raw) + 1e-7)
d.append(d35)

# d36..d40 from Shield V22:
n30_df = pd.read_csv(AREEB_DIR / "n30_oof.csv").sort_values("id")
xgb_oof = n30_df["xgb_oof"].values
d_xgb = rl_asym_fixed((rankdata(xgb_oof)-0.5)/n_train, alpha) - z_apex
d36 = d_xgb / (np.std(d_xgb) + 1e-7)
d.append(d36)

lm_oof = n30_df["lm_oof"].values
d_lm = rl_asym_fixed((rankdata(lm_oof)-0.5)/n_train, alpha) - z_apex
d37 = d_lm / (np.std(d_lm) + 1e-7)
d.append(d37)

d38_raw = d_lm * d1
d38 = d38_raw / (np.std(d38_raw) + 1e-7)
d.append(d38)

dk_df = pd.read_csv(PINNED_DIR / "davutkursun_xgb_glm_bag_oof.csv").sort_values("id")
dk_oof = dk_df["pred"].values
d_dk = rl_asym_fixed((rankdata(dk_oof)-0.5)/n_train, alpha) - z_apex
d39_raw = d_dk * d26
d39 = d39_raw / (np.std(d39_raw) + 1e-7)
d.append(d39)

d40 = d_dk / (np.std(d_dk) + 1e-7)
d.append(d40)

assert len(d) == 40, f"Expected 40 dimensions, got {len(d)}"

# Compute base delta & gated predictions for Shield V22
delta_base = sum(w22[i] * d[i] for i in range(40))
gate_base = 1.0 / (1.0 + np.exp(-k * (r_apex - r0)))
z_shield_base = z_apex + gate_base * delta_base

base_cal = apply_manifold(z_shield_base, zall21_mask)
base_auc = roc_auc_score(y, base_cal)
print(f"Base 40D Shield V22 CV (ZALL_21): {base_auc:.6f}", flush=True)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_aucs_base = [roc_auc_score(y[va], base_cal[va]) for _, va in skf.split(train, y)]
print(f"Base Mean Fold AUC: {np.mean(fold_aucs_base):.6f} (+/- {np.std(fold_aucs_base):.6f})\n", flush=True)

# Load Geometric Support Distance OOF
support_oof_df = pd.read_csv(AREEB99_DIR / "n29_support_oof.csv").sort_values("id")
support_dist = support_oof_df["support_distance"].values
print(f"Loaded Geometric Support Distance: non-zero count = {(support_dist > 0).sum():,}, max = {support_dist.max():.2f}")

candidates = {}

# 1. Direct Normalized Geometric Support Distance
d_dist_raw = support_dist - np.mean(support_dist)
candidates["Geometric_Support_Distance"] = d_dist_raw / (np.std(d_dist_raw) + 1e-7)

# 2. Bounded Nonlinear Tanh Support Distance: tanh(dist / 5.0)
d_tanh_dist = np.tanh(support_dist / 5.0)
d_tanh_dist_norm = (d_tanh_dist - np.mean(d_tanh_dist)) / (np.std(d_tanh_dist) + 1e-7)
candidates["Geometric_Tanh_Support_Distance"] = d_tanh_dist_norm

# 3. Geometric Support Distance x Monya LM Stack (d_dist x d37)
c_dist_lm = d_tanh_dist_norm * d37
candidates["Interaction_SupportDist_x_MonyaLM"] = c_dist_lm / (np.std(c_dist_lm) + 1e-7)

# 4. Geometric Support Distance x First-Party TabM (d_dist x d1)
c_dist_tabm = d_tanh_dist_norm * d1
candidates["Interaction_SupportDist_x_TabM_d1"] = c_dist_tabm / (np.std(c_dist_tabm) + 1e-7)

# 5. Geometric Support Distance x TabPFN V4 LGB (d_dist x d26)
c_dist_tabpfn = d_tanh_dist_norm * d26
candidates["Interaction_SupportDist_x_TabPFN_d26"] = c_dist_tabpfn / (np.std(c_dist_tabpfn) + 1e-7)

# 6. Geometric Support Distance x Davut Kursun XGB (d_dist x d40)
c_dist_dk = d_tanh_dist_norm * d40
candidates["Interaction_SupportDist_x_DavutKursun_d40"] = c_dist_dk / (np.std(c_dist_dk) + 1e-7)

# 7. Geometric Support Distance x EBM Dig (d_dist x d21)
c_dist_ebm = d_tanh_dist_norm * d21
candidates["Interaction_SupportDist_x_EBM_d21"] = c_dist_ebm / (np.std(c_dist_ebm) + 1e-7)

# 8. Calibrated Ensemble OOF vs Apex (from n30_oof.csv)
cal_oof = n30_df["calibrated_oof"].values
d_cal = rl_asym_fixed((rankdata(cal_oof)-0.5)/n_train, alpha) - z_apex
candidates["Candidate_Calibrated_OOF_vs_Apex"] = d_cal / (np.std(d_cal) + 1e-7)

# 9. Interaction: Calibrated OOF x TabPFN V4 LGB (d_cal x d26)
c_cal_pfn = d_cal * d26
candidates["Interaction_Calibrated_x_TabPFN_d26"] = c_cal_pfn / (np.std(c_cal_pfn) + 1e-7)

# 10. Interaction: Monya LM x TabPFN V4 LGB (d_lm x d26)
c_lm_pfn = d_lm * d26
candidates["Interaction_MonyaLM_x_TabPFN_d26"] = c_lm_pfn / (np.std(c_lm_pfn) + 1e-7)

# 11. Bounded Support Penalty Gate: tanh(dist/5) * ReLU(-d_xgb) * ReLU(-d_lm)
penalty_gate = d_tanh_dist * np.maximum(0, -d_xgb) * np.maximum(0, -d_lm)
candidates["Nonlinear_Support_Agreement_Penalty"] = penalty_gate / (np.std(penalty_gate) + 1e-7)

# 12. MegaYak GPT-2 Language Model OOF vs Apex
my_lm = np.load(MEGAYAK_LM_DIR / "lm_oof.npy")
d_mylm = rl_asym_fixed((rankdata(my_lm)-0.5)/n_train, alpha) - z_apex
candidates["Candidate_MegaYak_LM_vs_Apex"] = d_mylm / (np.std(d_mylm) + 1e-7)

# 13. Weni BPE CatBoost Depth-3 vs Apex
weni_cat_d3 = np.load(WENI_DIR / "oof_weni_bpe_cat_d3.npy")
d_wcat3 = rl_asym_fixed((rankdata(weni_cat_d3)-0.5)/n_train, alpha) - z_apex
candidates["Candidate_Weni_Cat_D3_vs_Apex"] = d_wcat3 / (np.std(d_wcat3) + 1e-7)

print(f"Total candidate vectors and interactions to screen: {len(candidates)}\n", flush=True)

test_weights = [-0.10, -0.06, -0.03, -0.01, 0.01, 0.03, 0.06, 0.10]
results = []

for name, vec in candidates.items():
    best_w = 0.0
    best_auc = base_auc
    for w in test_weights:
        z_cand = z_shield_base + gate_base * (w * vec)
        cal = apply_manifold(z_cand, zall21_mask)
        auc = roc_auc_score(y, cal)
        if auc > best_auc:
            best_auc = auc
            best_w = w
    
    lift = (best_auc - base_auc) * 1e5
    status = "WINNER 🏆" if lift >= 0.2 else ("POSITIVE ✅" if lift > 0.0 else "FLAT/NEGATIVE ❌")
    
    # 5-fold evaluation for positive candidates
    if best_w != 0.0:
        z_cand = z_shield_base + gate_base * (best_w * vec)
        cal = apply_manifold(z_cand, zall21_mask)
        f_aucs = [roc_auc_score(y[va], cal[va]) for _, va in skf.split(train, y)]
        mean_f = np.mean(f_aucs)
        std_f = np.std(f_aucs)
    else:
        mean_f = np.mean(fold_aucs_base)
        std_f = np.std(fold_aucs_base)
        
    print(f"[{status:15s}] {name:40s} | Best w={best_w:+.2f} | Pooled: {best_auc:.6f} ({lift:+.2f} pts) | Mean Fold: {mean_f:.6f} (+/- {std_f:.6f})", flush=True)
    results.append({
        "name": name,
        "weight": best_w,
        "pooled_auc": float(best_auc),
        "lift_pts": float(lift),
        "mean_fold_auc": float(mean_f),
        "std_fold_auc": float(std_f),
        "status": status
    })

results.sort(key=lambda x: x["lift_pts"], reverse=True)
out_file = EXP_DIR / "candidate_basis_v23_screening.json"
with open(out_file, "w") as f:
    json.dump(results, f, indent=2)

print("\n" + "=" * 80, flush=True)
print(f"✅ SCREENING COMPLETED IN {time.time() - t0:.1f}s. Results saved to {out_file}", flush=True)
print("Top 5 Winning Candidates for Shield V23:")
for r in results[:5]:
    print(f"  - {r['name']:40s}: Lift = {r['lift_pts']:+.2f} pts (w={r['weight']:+.2f})", flush=True)
print("=" * 80, flush=True)
