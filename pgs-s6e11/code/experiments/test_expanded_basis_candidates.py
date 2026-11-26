#!/usr/bin/env python3
"""
Test candidate directional vectors to expand from 10D to 12D/13D basis.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "dataset"
SUB_DIR = ROOT_DIR / "submission"
EXP_DIR = ROOT_DIR / "code/experiments"
OOF_DIR = ROOT_DIR / "oof_preds"

EXP9_DIR = ROOT_DIR / "code/exp9_stealth_fraud_specialist/output"
EXP12_DIR = ROOT_DIR / "code/experiments/exp12_output"
EXP14_DIR = ROOT_DIR / "code/experiments/exp14_output"
WENI_DIR = ROOT_DIR / "external_models/weni_bpe_pack"
DUAL_DIR = ROOT_DIR / "code/dual_neural_multiseed/output"
TABM_DIR = ROOT_DIR / "code/tabm_gpu/output"
BANK_DIR = ROOT_DIR / "external_models/oof_bank"
REALMLP_DIR = ROOT_DIR / "code/realmlp_gpu_v3/output"
CATBOOST_DIR = ROOT_DIR / "code/catboost_gpu_v2/output"
EXP7_DIR = ROOT_DIR / "code/exp7_neural_margin_embeddings/output"

train = pd.read_csv(DATA_DIR / "train.csv")
y = train["is_fraud"].values.astype(int)
n_train = len(y)

zall_mask = np.load(EXP_DIR / "zall_19_train_mask.npy")

def apply_manifold(preds, mask):
    n_total = len(preds)
    n_zero = mask.sum()
    r = np.zeros(n_total, dtype=np.float64)
    r[mask] = (rankdata(preds[mask]) - 0.5) / n_total
    r[~mask] = (n_zero + rankdata(preds[~mask]) - 0.5) / n_total
    return r

def rl_asym_fixed(r: np.ndarray, alpha: float) -> np.ndarray:
    r_scaled = r ** alpha
    r_scaled = np.clip(r_scaled, 1e-7, 1.0 - 1e-7)
    return np.log(r_scaled / (1.0 - r_scaled))

# Load V14 base models
oof_apex = np.load(SUB_DIR / "oof_grand_apex_mega_ensemble.npy")
r_apex = (rankdata(oof_apex) - 0.5) / n_train

oof_tabm = np.load(TABM_DIR / "oof_tabm.npy")
r_tabm = (rankdata(oof_tabm) - 0.5) / n_train

oof_dual = np.load(DUAL_DIR / "oof_dual_neural_bag3.npy")
r_dual = (rankdata(oof_dual) - 0.5) / n_train

oof_res = np.load(DUAL_DIR / "oof_resnet_bag3.npy")
r_res = (rankdata(oof_res) - 0.5) / n_train

oof_ft = np.load(DUAL_DIR / "oof_ft_transformer_bag3.npy")
r_ft = (rankdata(oof_ft) - 0.5) / n_train

oof_gb = np.load(BANK_DIR / "oof_gb_bag10.npy")
r_gb = (rankdata(oof_gb) - 0.5) / n_train

oof_ohk = np.load(BANK_DIR / "oof_gb_ohk.npy")
r_ohk = (rankdata(oof_ohk) - 0.5) / n_train

oof_l3 = np.load(BANK_DIR / "oof_lgb_diglead_l3.npy")
r_l3 = (rankdata(oof_l3) - 0.5) / n_train

oof_l4 = np.load(BANK_DIR / "oof_lgb_diglead_l4.npy")
r_l4 = (rankdata(oof_l4) - 0.5) / n_train

oof_realmlp_bpe = np.load(WENI_DIR / "oof_weni_realmlp_bpe_v2.npy")
r_bpe = (rankdata(oof_realmlp_bpe) - 0.5) / n_train

oof_stealth = np.load(EXP9_DIR / "oof_stealth_specialist.npy")
r_stealth = (rankdata(oof_stealth) - 0.5) / n_train

oof_pseudo = np.load(EXP12_DIR / "oof_pseudo_lgb.npy")
r_pseudo = (rankdata(oof_pseudo) - 0.5) / n_train

oof_v3 = np.load(REALMLP_DIR / "oof_realmlp_v3.npy")
r_v3 = (rankdata(oof_v3) - 0.5) / n_train

oof_exp14_delta = np.load(EXP14_DIR / "oof_exp14_specialist_delta.npy")
exp14_med = float(np.median(oof_exp14_delta))
d9_norm = oof_exp14_delta - exp14_med

oof_cb = np.load(CATBOOST_DIR / "oof_catboost_gpu_v2.npy")
r_cb = (rankdata(oof_cb) - 0.5) / n_train

# Candidate new vectors:
# C1: Yekenot TabM
df_yk = pd.read_csv(ROOT_DIR / "external_models/yekenot_tabm_pytabkit/oof_preds.csv")
r_yk = (rankdata(df_yk["is_fraud"].values) - 0.5) / n_train

# C2: Exp7 Neural Margin
oof_exp7 = np.load(EXP7_DIR / "oof_exp7_neural.npy")
r_exp7 = (rankdata(oof_exp7) - 0.5) / n_train

# C3: EBM (Explainable Boosting Machine) vs XGBoost
oof_gbe = np.load(BANK_DIR / "oof_gbe_bag3.npy")
r_gbe = (rankdata(oof_gbe) - 0.5) / n_train
oof_gbx = np.load(BANK_DIR / "oof_gbx_bag5.npy")
r_gbx = (rankdata(oof_gbx) - 0.5) / n_train

# C4: TabM PWL V3
oof_pwl = np.load(ROOT_DIR / "code/tabm_gpu_v3/output/oof_tabm_pwl_v3.npy")
r_pwl = (rankdata(oof_pwl) - 0.5) / n_train

alpha = 3.9747
r0 = 0.2399
k = 44.2144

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

w_v14 = np.array([
    0.02674, 0.07541, 0.17822, 0.13512, 0.02107,
    0.00401, 0.00028, -0.06074, 0.00844, 0.00225
])

delta_v14 = (w_v14[0]*d1 + w_v14[1]*d2 + w_v14[2]*d3 + w_v14[3]*d4 + 
             w_v14[4]*d5 + w_v14[5]*d6 + w_v14[6]*d7 + w_v14[7]*d8 + 
             w_v14[8]*d9 + w_v14[9]*d10)
gate = 1.0 / (1.0 + np.exp(-k * (r_apex - r0)))
z_v14 = z_apex + gate * delta_v14
r_v14 = apply_manifold((rankdata(z_v14) - 0.5) / n_train, zall_mask)
base_auc = roc_auc_score(y, r_v14)
print(f"Base Shield V14 Reconstructed AUC: {base_auc:.6f}")

candidate_vectors = {
    "Yekenot_TabM_vs_Apex": rl_asym_fixed(r_yk, alpha) - z_apex,
    "Exp7_Neural_vs_Apex": rl_asym_fixed(r_exp7, alpha) - z_apex,
    "EBM_vs_XGBoost": rl_asym_fixed(r_gbe, alpha) - rl_asym_fixed(r_gbx, alpha),
    "TabM_PWL_vs_Apex": rl_asym_fixed(r_pwl, alpha) - z_apex,
    "Yekenot_TabM_vs_TabM_GPU": rl_asym_fixed(r_yk, alpha) - rl_asym_fixed(r_tabm, alpha),
}

print("\n--- 1D Line-Search for each Candidate Vector on top of V14 ---")
for name, d_cand in candidate_vectors.items():
    best_lift = 0.0
    best_weight = 0.0
    for weight in np.linspace(-0.05, 0.05, 41):
        if weight == 0:
            continue
        z_cand = z_apex + gate * (delta_v14 + weight * d_cand)
        r_cand = apply_manifold((rankdata(z_cand) - 0.5) / n_train, zall_mask)
        cand_auc = roc_auc_score(y, r_cand)
        lift = (cand_auc - base_auc) * 1e5
        if lift > best_lift:
            best_lift = lift
            best_weight = weight
    print(f"{name:28s} | Best Weight: {best_weight:+.4f} | Peak Gain: {best_lift:+.2f} pts | AUC: {base_auc + best_lift*1e-5:.6f}")
