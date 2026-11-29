#!/usr/bin/env python3
"""
================================================================================
Ultra-Fast Candidate Basis Vector & Interaction Screening for Shield V22.
Baseline: 35D Basis (Shield V21) + Gold-Standard ZALL_21 Manifold = 0.953234 CV.
================================================================================
Screening Novel External OOFs & Higher-Order Covariances:
  1. Monya1 34-Model LM Stack OOF vs Apex (from n30_oof.csv)
  2. Cartoonistbeard XGBoost OOF vs Apex (from n30_oof.csv)
  3. Calibrated Ensemble OOF vs Apex (from n30_oof.csv)
  4. Davut Kursun 10-Bag XGBoost GLM OOF vs Apex
  5. TabPFN V6 GLM10 Pair OOF vs Apex
  6. MegaYak GPT-2 Language Model OOF vs Apex
  7. Weni BPE CatBoost Depth-3 OOF vs Apex
  8. Weni BPE CatBoost Depth-5 OOF vs Apex
  9. Interaction: Monya LM x TabPFN V4 LGB (d_lm x d26)
  10. Interaction: Monya LM x First-Party TabM (d_lm x d1)
  11. Interaction: Davut Kursun XGB x ResNet Entity Embeddings (d_dk x d2)
  12. Interaction: Tree Diversity x RealMLP RawDig (d3 x d25)
  13. Interaction: LGB DigLead L3/L4 x TabPFN V4 LGB (d4 x d26)
  14. Interaction: Calibrated OOF x TabPFN V4 LGB (d_cal x d26)
  15. Nonlinear Bounded Tanh: tanh(d_lm) x d26
  16. Nonlinear Asymmetric Rectification: ReLU(d_lm) - ReLU(-d_dk)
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
PINNED_DIR = ROOT_DIR / "external_models/pinned_inputs"

t0 = time.time()
print("=" * 80, flush=True)
print("🔍 LAUNCHING ULTRA-FAST SHIELD V22 BASIS & COVARIANCE SCREENING (ZALL_21)", flush=True)
print("=" * 80, flush=True)

train = pd.read_csv(DATA_DIR / "train.csv")
y = train["is_fraud"].values.astype(int)
n_train = len(y)

# Load Gold-Standard ZALL_21 mask
zall21_mask = np.load(EXP_DIR / "zall_21_train_mask.npy")
print(f"ZALL_21 Manifold Active: {zall21_mask.sum():,} ({zall21_mask.mean():.2%}) | Frauds: {y[zall21_mask].sum()}", flush=True)

# Load Shield V21 parameters
with open(EXP_DIR / "shield_v21_params.json", "r") as f:
    p21 = json.load(f)

w21 = np.array(p21["weights"])
alpha = p21["alpha"]
r0 = p21["r0"]
k = p21["k"]
print(f"Loaded Shield V21 Baseline: alpha={alpha:.4f}, r0={r0:.4f}, k={k:.4f}, n_weights={len(w21)}", flush=True)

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

# Reconstruct 35D base vectors
print("Reconstructing 35D Shield V21 base engine...", flush=True)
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

# V21 Dimensions:
# d31: d3 x d26
d31_raw = d3 * d26
d31 = d31_raw / (np.std(d31_raw) + 1e-7)
d.append(d31)

# d32: d5 x d21
d32_raw = d5 * d21
d32 = d32_raw / (np.std(d32_raw) + 1e-7)
d.append(d32)

# d33: d26 x d2
d33_raw = d26 * d2
d33 = d33_raw / (np.std(d33_raw) + 1e-7)
d.append(d33)

# d34: tanh(d1) x d26
d34_raw = np.tanh(d1) * d26
d34 = d34_raw / (np.std(d34_raw) + 1e-7)
d.append(d34)

# d35: ReLU(d27) - ReLU(-d28)
d35_raw = np.maximum(0, d27) - np.maximum(0, -d28)
d35 = d35_raw / (np.std(d35_raw) + 1e-7)
d.append(d35)

assert len(d) == 35, f"Expected 35 dimensions, got {len(d)}"

# Compute base delta & gated predictions for Shield V21
delta_base = sum(w21[i] * d[i] for i in range(35))
gate_base = 1.0 / (1.0 + np.exp(-k * (r_apex - r0)))
z_shield_base = z_apex + gate_base * delta_base

base_cal = apply_manifold(z_shield_base, zall21_mask)
base_auc = roc_auc_score(y, base_cal)
print(f"Base 35D Shield V21 CV (ZALL_21): {base_auc:.6f}", flush=True)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_aucs_base = [roc_auc_score(y[va], base_cal[va]) for _, va in skf.split(train, y)]
print(f"Base Mean Fold AUC: {np.mean(fold_aucs_base):.6f} (+/- {np.std(fold_aucs_base):.6f})\n", flush=True)

# Load New Candidate OOFs:
print("Loading novel candidates for Shield V22 screening...", flush=True)
candidates = {}

# 1. Monya1 LM Stack OOF vs Apex
n30_df = pd.read_csv(AREEB_DIR / "n30_oof.csv").sort_values("id")
lm_oof = n30_df["lm_oof"].values
d_lm = rl_asym_fixed((rankdata(lm_oof)-0.5)/n_train, alpha) - z_apex
candidates["Candidate_Monya_LM_vs_Apex"] = d_lm / (np.std(d_lm) + 1e-7)

# 2. Cartoonistbeard XGBoost OOF vs Apex
xgb_oof = n30_df["xgb_oof"].values
d_xgb = rl_asym_fixed((rankdata(xgb_oof)-0.5)/n_train, alpha) - z_apex
candidates["Candidate_Cartoonist_XGB_vs_Apex"] = d_xgb / (np.std(d_xgb) + 1e-7)

# 3. Calibrated OOF vs Apex
cal_oof = n30_df["calibrated_oof"].values
d_cal = rl_asym_fixed((rankdata(cal_oof)-0.5)/n_train, alpha) - z_apex
candidates["Candidate_Calibrated_OOF_vs_Apex"] = d_cal / (np.std(d_cal) + 1e-7)

# 4. Davut Kursun XGB-GLM Bag OOF vs Apex
dk_df = pd.read_csv(PINNED_DIR / "davutkursun_xgb_glm_bag_oof.csv").sort_values("id")
dk_oof = dk_df["pred"].values
d_dk = rl_asym_fixed((rankdata(dk_oof)-0.5)/n_train, alpha) - z_apex
candidates["Candidate_DavutKursun_XGB_vs_Apex"] = d_dk / (np.std(d_dk) + 1e-7)

# 5. TabPFN V6 GLM10 Pair OOF vs Apex
p6_df = pd.read_csv(TABPFN_DIR / "pair_oof_v6_glm10.csv").sort_values("id")
d_p6 = rl_asym_fixed((rankdata(p6_df["is_fraud"].values)-0.5)/n_train, alpha) - z_apex
candidates["Candidate_TabPFN_V6_GLM10_vs_Apex"] = d_p6 / (np.std(d_p6) + 1e-7)

# 6. MegaYak LM OOF vs Apex
my_lm = np.load(MEGAYAK_LM_DIR / "lm_oof.npy")
d_mylm = rl_asym_fixed((rankdata(my_lm)-0.5)/n_train, alpha) - z_apex
candidates["Candidate_MegaYak_LM_vs_Apex"] = d_mylm / (np.std(d_mylm) + 1e-7)

# 7. Weni BPE CatBoost Depth-3 vs Apex
weni_cat_d3 = np.load(WENI_DIR / "oof_weni_bpe_cat_d3.npy")
d_wcat3 = rl_asym_fixed((rankdata(weni_cat_d3)-0.5)/n_train, alpha) - z_apex
candidates["Candidate_Weni_Cat_D3_vs_Apex"] = d_wcat3 / (np.std(d_wcat3) + 1e-7)

# 8. Weni BPE CatBoost Depth-5 vs Apex
weni_cat_d5 = np.load(WENI_DIR / "oof_weni_bpe_cat_d5.npy")
d_wcat5 = rl_asym_fixed((rankdata(weni_cat_d5)-0.5)/n_train, alpha) - z_apex
candidates["Candidate_Weni_Cat_D5_vs_Apex"] = d_wcat5 / (np.std(d_wcat5) + 1e-7)

# 9. Interaction: Monya LM x TabPFN V4 LGB (d_lm x d26)
c9_raw = d_lm * d26
candidates["Interaction_MonyaLM_x_TabPFN_d26"] = c9_raw / (np.std(c9_raw) + 1e-7)

# 10. Interaction: Monya LM x First-Party TabM (d_lm x d1)
c10_raw = d_lm * d1
candidates["Interaction_MonyaLM_x_TabM_d1"] = c10_raw / (np.std(c10_raw) + 1e-7)

# 11. Interaction: Davut Kursun XGB x ResNet Entity Embeddings (d_dk x d2)
c11_raw = d_dk * d2
candidates["Interaction_DavutKursun_x_ResNet_d2"] = c11_raw / (np.std(c11_raw) + 1e-7)

# 12. Interaction: Tree Diversity x RealMLP RawDig (d3 x d25)
c12_raw = d3 * d25
candidates["Interaction_GBDiversity_d3_x_RawDig_d25"] = c12_raw / (np.std(c12_raw) + 1e-7)

# 13. Interaction: LGB DigLead L3/L4 x TabPFN V4 LGB (d4 x d26)
c13_raw = d4 * d26
candidates["Interaction_LGB_d4_x_TabPFN_d26"] = c13_raw / (np.std(c13_raw) + 1e-7)

# 14. Interaction: Calibrated OOF x TabPFN V4 LGB (d_cal x d26)
c14_raw = d_cal * d26
candidates["Interaction_Calibrated_x_TabPFN_d26"] = c14_raw / (np.std(c14_raw) + 1e-7)

# 15. Nonlinear Bounded Tanh: tanh(d_lm) x d26
c15_raw = np.tanh(d_lm) * d26
candidates["Nonlinear_Tanh_MonyaLM_x_d26"] = c15_raw / (np.std(c15_raw) + 1e-7)

# 16. Nonlinear Asymmetric Rectification: ReLU(d_lm) - ReLU(-d_dk)
c16_raw = np.maximum(0, d_lm) - np.maximum(0, -d_dk)
candidates["Nonlinear_Rectified_MonyaLM_DavutKursun"] = c16_raw / (np.std(c16_raw) + 1e-7)

# 17. Interaction: Davut Kursun x TabPFN V4 LGB (d_dk x d26)
c17_raw = d_dk * d26
candidates["Interaction_DavutKursun_x_TabPFN_d26"] = c17_raw / (np.std(c17_raw) + 1e-7)

# 18. Interaction: Monya LM x RealMLP BPE (d_lm x d5)
c18_raw = d_lm * d5
candidates["Interaction_MonyaLM_x_RealMLP_BPE_d5"] = c18_raw / (np.std(c18_raw) + 1e-7)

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
out_file = EXP_DIR / "candidate_basis_v22_screening.json"
with open(out_file, "w") as f:
    json.dump(results, f, indent=2)

print("\n" + "=" * 80, flush=True)
print(f"✅ SCREENING COMPLETED IN {time.time() - t0:.1f}s. Results saved to {out_file}", flush=True)
print("Top 5 Winning Candidates for Shield V22:")
for r in results[:5]:
    print(f"  - {r['name']:40s}: Lift = {r['lift_pts']:+.2f} pts (w={r['weight']:+.2f})", flush=True)
print("=" * 80, flush=True)
