#!/usr/bin/env python3
"""
================================================================================
Continuous Nelder-Mead Joint Optimization of 35-Dimensional Shield V21 Engine.
Evaluated strictly under Gold-Standard ZALL_21 Manifold (79,988 train accounts).
================================================================================
Basis Dimensions:
  - d1..d30: 30D Basis from Shield V20 (TabM, ResNet, GB diversity, LGB L3/L4,
             Weni RealMLP BPE, Stealth, Pseudo LGB, RealMLP v3, Exp14 delta,
             CatBoost, YK, Exp7, GBE/GBX, Bizzi LGB4/XGB2/GLMBoost, TabM PWL,
             LGB L2, Weni TabM BPE, EBM Dig, RealMLP Dig, d17xd18, d18xd19,
             RealMLP RawDig, TabPFN V4 LGB, d1xd26, d2xd25, MegaYak GLM Cnt, d20xd21)
  - d31: Interaction d3 x d26 (Tree Diversity GB Bag10/OHK x TabPFN V4 LGB) - Screened +2.54 pts
  - d32: Interaction d5 x d21 (Weni RealMLP BPE x EBM Dig GAM)             - Screened +0.51 pts
  - d33: Interaction d26 x d2 (TabPFN V4 LGB x ResNet Entity Embeddings)   - Screened +0.44 pts
  - d34: Nonlinear Tanh d1 x d26 (Bounded TabM x TabPFN V4 LGB)           - Screened +0.40 pts
  - d35: Nonlinear Rectified d27 - d28 (ReLU(d27) - ReLU(-d28))            - Screened +0.30 pts
Jointly optimizes:
  - 35 continuous directional weights w[0]..w[34]
  - Sigmoid gate threshold r0
  - Sigmoid gate sharpness k
  - Asymmetric rare-event power exponent alpha
================================================================================
"""

import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "dataset"
EXP_DIR = ROOT_DIR / "code/experiments"
SUB_DIR = ROOT_DIR / "submission"
OOF_DIR = ROOT_DIR / "oof_preds"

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

def main():
    t0 = time.time()
    print("=" * 80, flush=True)
    print("🚀 LAUNCHING 35D CONTINUOUS SHIELD V21 ENGINE OPTIMIZER (ZALL_21)", flush=True)
    print("=" * 80, flush=True)

    train = pd.read_csv(DATA_DIR / "train.csv")
    y = train["is_fraud"].values.astype(int)
    n_train = len(y)

    zall21_mask = np.load(EXP_DIR / "zall_21_train_mask.npy")
    print(f"ZALL_21 Manifold Active: {zall21_mask.sum():,} ({zall21_mask.mean():.2%}) | Frauds: {y[zall21_mask].sum()}", flush=True)

    def apply_manifold(preds: np.ndarray, mask: np.ndarray) -> np.ndarray:
        n_total = len(preds)
        n_zero = mask.sum()
        r = np.zeros(n_total, dtype=np.float64)
        r[mask] = (rankdata(preds[mask]) - 0.5) / n_total
        r[~mask] = (n_zero + rankdata(preds[~mask]) - 0.5) / n_total
        return r

    print("Loading component rank data...", flush=True)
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

    oof_bpe = np.load(WENI_DIR / "oof_weni_realmlp_bpe_v2.npy")
    r_bpe = (rankdata(oof_bpe) - 0.5) / n_train

    oof_stealth = np.load(EXP9_DIR / "oof_stealth_specialist.npy")
    r_stealth = (rankdata(oof_stealth) - 0.5) / n_train

    oof_pseudo = np.load(EXP12_DIR / "oof_pseudo_lgb.npy")
    r_pseudo = (rankdata(oof_pseudo) - 0.5) / n_train

    oof_v3 = np.load(REALMLP_DIR / "oof_realmlp_v3.npy")
    r_v3 = (rankdata(oof_v3) - 0.5) / n_train

    oof_exp14_delta = np.load(EXP14_DIR / "oof_exp14_specialist_delta.npy")
    d9_norm = oof_exp14_delta - float(np.median(oof_exp14_delta))

    oof_cb = np.load(CATBOOST_DIR / "oof_catboost_gpu_v2.npy")
    r_cb = (rankdata(oof_cb) - 0.5) / n_train

    df_yk = pd.read_csv(YK_DIR / "oof_preds.csv")
    r_yk = (rankdata(df_yk["is_fraud"].values) - 0.5) / n_train

    oof_exp7 = np.load(EXP7_DIR / "oof_exp7_neural.npy")
    r_exp7 = (rankdata(oof_exp7) - 0.5) / n_train

    oof_gbe = np.load(BANK_DIR / "oof_gbe_bag3.npy")
    r_gbe = (rankdata(oof_gbe) - 0.5) / n_train

    oof_gbx = np.load(BANK_DIR / "oof_gbx_bag5.npy")
    r_gbx = (rankdata(oof_gbx) - 0.5) / n_train

    b_df = pd.read_csv(BIZZI_DIR / "oof.csv")
    r_bizzi_lgb4 = (rankdata(b_df["lgb4"].values) - 0.5) / n_train
    r_bizzi_xgb2 = (rankdata(b_df["xgb2"].values) - 0.5) / n_train
    r_bizzi_glmboost = (rankdata(b_df["glmboost"].values) - 0.5) / n_train

    oof_tabm_pwl = np.load(TABM_V3_DIR / "oof_tabm_pwl_v3.npy")
    r_tabm_pwl = (rankdata(oof_tabm_pwl) - 0.5) / n_train

    oof_lgb_l2 = np.load(BANK_DIR / "oof_lgb_diglead_l2.npy")
    r_lgb_l2 = (rankdata(oof_lgb_l2) - 0.5) / n_train

    oof_weni_tabm_bpe = np.load(WENI_DIR / "oof_weni_tabm_bpe.npy")
    r_weni_tabm_bpe = (rankdata(oof_weni_tabm_bpe) - 0.5) / n_train

    oof_ebm_dig = np.load(BANK_DIR / "oof_ebm_dig_bag.npy")
    r_ebm_dig = (rankdata(oof_ebm_dig) - 0.5) / n_train

    oof_realmlp_dig = np.load(BANK_DIR / "oof_realmlp_dig.npy")
    r_realmlp_dig = (rankdata(oof_realmlp_dig) - 0.5) / n_train

    oof_realmlp_rawdig = np.load(BANK_DIR / "oof_realmlp_rawdig.npy")
    r_realmlp_rawdig = (rankdata(oof_realmlp_rawdig) - 0.5) / n_train

    tabpfn_df = pd.read_csv(TABPFN_DIR / "pair_oof_v4_lgb_tuned.csv")
    r_tp_lgb = (rankdata(tabpfn_df["is_fraud"].values) - 0.5) / n_train

    oof_my_cnt = np.load(MEGAYAK_DIG_DIR / "oof_glm_cnt.npy")
    r_my_cnt = (rankdata(oof_my_cnt) - 0.5) / n_train

    print("All component ranks loaded successfully.", flush=True)

    # Load Shield V20 parameters
    with open(EXP_DIR / "shield_v20_params.json", "r") as f:
        p20 = json.load(f)

    w20 = p20["weights"]
    r0_init = p20["r0"]
    k_init = p20["k"]
    alpha_init = p20["alpha"]

    # Parameter vector: 35 weights + r0 + k + alpha (38 total)
    # Initialize new V21 weights from screening winners:
    # w[30] (d31: d3 x d26) = +0.10
    # w[31] (d32: d5 x d21) = -0.08
    # w[32] (d33: d26 x d2) = +0.08
    # w[33] (d34: tanh(d1) x d26) = -0.03
    # w[34] (d35: ReLU(d27) - ReLU(-d28)) = -0.05
    new_weights_init = [0.10, -0.08, 0.08, -0.03, -0.05]
    param_init = np.array(w20 + new_weights_init + [r0_init, k_init, alpha_init], dtype=np.float64)

    def rl_asym_fixed(r: np.ndarray, alpha_val: float) -> np.ndarray:
        r_scaled = r ** alpha_val
        r_scaled = np.clip(r_scaled, 1e-7, 1.0 - 1e-7)
        return np.log(r_scaled / (1.0 - r_scaled))

    def evaluate_pipeline(params):
        w = params[:35]
        r0 = params[35]
        k = params[36]
        alpha = params[37]
        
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
        d11 = rl_asym_fixed(r_yk, alpha) - z_apex
        d12 = rl_asym_fixed(r_exp7, alpha) - z_apex
        d13 = rl_asym_fixed(r_gbe, alpha) - rl_asym_fixed(r_gbx, alpha)
        d14 = rl_asym_fixed(r_bizzi_lgb4, alpha) - z_apex
        d15 = rl_asym_fixed(r_bizzi_xgb2, alpha) - z_apex
        d16 = rl_asym_fixed(r_tabm_pwl, alpha) - z_apex
        d17 = rl_asym_fixed(r_bizzi_glmboost, alpha) - rl_asym_fixed(r_bizzi_xgb2, alpha)
        d18 = rl_asym_fixed(r_tabm_pwl, alpha) - rl_asym_fixed(r_bizzi_lgb4, alpha)
        d19 = rl_asym_fixed(r_lgb_l2, alpha) - rl_asym_fixed(r_l4, alpha)
        d20 = rl_asym_fixed(r_weni_tabm_bpe, alpha) - rl_asym_fixed(r_tabm_pwl, alpha)
        d21 = rl_asym_fixed(r_ebm_dig, alpha) - z_apex
        d22 = rl_asym_fixed(r_realmlp_dig, alpha) - z_apex
        
        d23_raw = d17 * d18
        d23 = d23_raw / (np.std(d23_raw) + 1e-7)
        
        d24_raw = d18 * d19
        d24 = d24_raw / (np.std(d24_raw) + 1e-7)
        
        d25 = rl_asym_fixed(r_realmlp_rawdig, alpha) - z_apex
        d26 = rl_asym_fixed(r_tp_lgb, alpha) - z_apex
        
        d27_raw = d1 * d26
        d27 = d27_raw / (np.std(d27_raw) + 1e-7)
        
        d28_raw = d2 * d25
        d28 = d28_raw / (np.std(d28_raw) + 1e-7)
        
        d29 = rl_asym_fixed(r_my_cnt, alpha) - z_apex
        
        d30_raw = d20 * d21
        d30 = d30_raw / (np.std(d30_raw) + 1e-7)
        
        # V21 Additions:
        d31_raw = d3 * d26
        d31 = d31_raw / (np.std(d31_raw) + 1e-7)
        
        d32_raw = d5 * d21
        d32 = d32_raw / (np.std(d32_raw) + 1e-7)
        
        d33_raw = d26 * d2
        d33 = d33_raw / (np.std(d33_raw) + 1e-7)
        
        d34_raw = np.tanh(d1) * d26
        d34 = d34_raw / (np.std(d34_raw) + 1e-7)
        
        d35_raw = np.maximum(0, d27) - np.maximum(0, -d28)
        d35 = d35_raw / (np.std(d35_raw) + 1e-7)
        
        delta_total = (w[0]*d1 + w[1]*d2 + w[2]*d3 + w[3]*d4 + 
                       w[4]*d5 + w[5]*d6 + w[6]*d7 + w[7]*d8 + 
                       w[8]*d9 + w[9]*d10 + w[10]*d11 + w[11]*d12 + 
                       w[12]*d13 + w[13]*d14 + w[14]*d15 + w[15]*d16 + 
                       w[16]*d17 + w[17]*d18 + w[18]*d19 + w[19]*d20 + 
                       w[20]*d21 + w[21]*d22 + w[22]*d23 + w[23]*d24 + 
                       w[24]*d25 + w[25]*d26 + w[26]*d27 + w[27]*d28 + 
                       w[28]*d29 + w[29]*d30 + w[30]*d31 + w[31]*d32 + 
                       w[32]*d33 + w[33]*d34 + w[34]*d35)
                       
        gate = 1.0 / (1.0 + np.exp(-k * (r_apex - r0)))
        z_shield = z_apex + gate * delta_total
        r_cal = apply_manifold(z_shield, zall21_mask)
        return roc_auc_score(y, r_cal)

    auc_init = evaluate_pipeline(param_init)
    print(f"\nInitial 35D Shield V21 Candidate AUC: {auc_init:.6f} (+{(auc_init - 0.953216)*1e5:+.2f} pts over Shield V20)", flush=True)

    best_auc = [auc_init]
    best_params = [param_init.copy()]
    iteration = [0]

    def objective(params):
        iteration[0] += 1
        w = params[:35]
        r0 = params[35]
        k = params[36]
        alpha = params[37]
        
        reg_w = 0.01 * np.sum(np.maximum(0, np.abs(w) - 0.35)**2)
        reg_r0 = 0.1 * ((r0 - 0.13)**2) if (r0 < 0.08 or r0 > 0.25) else 0.0
        reg_k = 0.001 * ((k - 13.5)**2) if (k < 6.0 or k > 30.0) else 0.0
        reg_alpha = 0.05 * ((alpha - 3.37)**2) if (alpha < 2.5 or alpha > 4.5) else 0.0
        
        auc = evaluate_pipeline(params)
        score = -(auc - (reg_w + reg_r0 + reg_k + reg_alpha))
        
        if auc > best_auc[0]:
            diff = (auc - 0.953216) * 1e5
            best_auc[0] = auc
            best_params[0] = params.copy()
            print(f"  [Iter {iteration[0]:3d}] 🏆 New Peak AUC: {auc:.6f} ({diff:+.2f} pts over V20) | alpha={alpha:.3f}, r0={r0:.3f}, k={k:.1f} | d31={w[30]:.4f}, d32={w[31]:.4f}, d33={w[32]:.4f}, d34={w[33]:.4f}, d35={w[34]:.4f}", flush=True)
            
        return score

    print("\nStarting Nelder-Mead Continuous 35D + Gate + Alpha Optimization...", flush=True)
    res = minimize(
        objective,
        param_init,
        method="Nelder-Mead",
        options={"maxiter": 350, "disp": True, "xatol": 1e-4, "fatol": 1e-7}
    )

    opt_p = best_params[0]
    opt_w = opt_p[:35].tolist()
    opt_r0 = float(opt_p[35])
    opt_k = float(opt_p[36])
    opt_alpha = float(opt_p[37])
    final_pooled_auc = float(best_auc[0])

    print("\n" + "=" * 80, flush=True)
    print("🏆 FINAL OPTIMIZATION CONVERGENCE:", flush=True)
    print(f"  Final Shield V21 Pooled AUC: {final_pooled_auc:.6f} (+{(final_pooled_auc - 0.953216)*1e5:+.2f} pts over V20)", flush=True)
    print(f"  Optimal Alpha: {opt_alpha:.6f}", flush=True)
    print(f"  Optimal r0:    {opt_r0:.6f}", flush=True)
    print(f"  Optimal k:     {opt_k:.6f}", flush=True)
    print(f"  Optimal Weights (35D): {[round(x, 6) for x in opt_w]}", flush=True)

    # Compute final full OOF predictions & fold metrics
    z_apex = rl_asym_fixed(r_apex, opt_alpha)
    d1 = rl_asym_fixed(r_tabm, opt_alpha) - rl_asym_fixed(r_dual, opt_alpha)
    d2 = rl_asym_fixed(r_res, opt_alpha) - rl_asym_fixed(r_ft, opt_alpha)
    d3 = rl_asym_fixed(r_gb, opt_alpha) - rl_asym_fixed(r_ohk, opt_alpha)
    d4 = rl_asym_fixed(r_l3, opt_alpha) - rl_asym_fixed(r_l4, opt_alpha)
    d5 = rl_asym_fixed(r_bpe, opt_alpha) - z_apex
    d6 = rl_asym_fixed(r_stealth, opt_alpha) - z_apex
    d7 = rl_asym_fixed(r_pseudo, opt_alpha) - z_apex
    d8 = rl_asym_fixed(r_v3, opt_alpha) - z_apex
    d9 = d9_norm
    d10 = rl_asym_fixed(r_cb, opt_alpha) - z_apex
    d11 = rl_asym_fixed(r_yk, opt_alpha) - z_apex
    d12 = rl_asym_fixed(r_exp7, opt_alpha) - z_apex
    d13 = rl_asym_fixed(r_gbe, opt_alpha) - rl_asym_fixed(r_gbx, opt_alpha)
    d14 = rl_asym_fixed(r_bizzi_lgb4, opt_alpha) - z_apex
    d15 = rl_asym_fixed(r_bizzi_xgb2, opt_alpha) - z_apex
    d16 = rl_asym_fixed(r_tabm_pwl, opt_alpha) - z_apex
    d17 = rl_asym_fixed(r_bizzi_glmboost, opt_alpha) - rl_asym_fixed(r_bizzi_xgb2, opt_alpha)
    d18 = rl_asym_fixed(r_tabm_pwl, opt_alpha) - rl_asym_fixed(r_bizzi_lgb4, opt_alpha)
    d19 = rl_asym_fixed(r_lgb_l2, opt_alpha) - rl_asym_fixed(r_l4, opt_alpha)
    d20 = rl_asym_fixed(r_weni_tabm_bpe, opt_alpha) - rl_asym_fixed(r_tabm_pwl, opt_alpha)
    d21 = rl_asym_fixed(r_ebm_dig, opt_alpha) - z_apex
    d22 = rl_asym_fixed(r_realmlp_dig, opt_alpha) - z_apex

    d23_raw = d17 * d18
    d23 = d23_raw / (np.std(d23_raw) + 1e-7)

    d24_raw = d18 * d19
    d24 = d24_raw / (np.std(d24_raw) + 1e-7)

    d25 = rl_asym_fixed(r_realmlp_rawdig, opt_alpha) - z_apex
    d26 = rl_asym_fixed(r_tp_lgb, opt_alpha) - z_apex

    d27_raw = d1 * d26
    d27 = d27_raw / (np.std(d27_raw) + 1e-7)

    d28_raw = d2 * d25
    d28 = d28_raw / (np.std(d28_raw) + 1e-7)

    d29 = rl_asym_fixed(r_my_cnt, opt_alpha) - z_apex

    d30_raw = d20 * d21
    d30 = d30_raw / (np.std(d30_raw) + 1e-7)

    d31_raw = d3 * d26
    d31 = d31_raw / (np.std(d31_raw) + 1e-7)

    d32_raw = d5 * d21
    d32 = d32_raw / (np.std(d32_raw) + 1e-7)

    d33_raw = d26 * d2
    d33 = d33_raw / (np.std(d33_raw) + 1e-7)

    d34_raw = np.tanh(d1) * d26
    d34 = d34_raw / (np.std(d34_raw) + 1e-7)

    d35_raw = np.maximum(0, d27) - np.maximum(0, -d28)
    d35 = d35_raw / (np.std(d35_raw) + 1e-7)

    delta_final = (opt_w[0]*d1 + opt_w[1]*d2 + opt_w[2]*d3 + opt_w[3]*d4 + 
                   opt_w[4]*d5 + opt_w[5]*d6 + opt_w[6]*d7 + opt_w[7]*d8 + 
                   opt_w[8]*d9 + opt_w[9]*d10 + opt_w[10]*d11 + opt_w[11]*d12 + 
                   opt_w[12]*d13 + opt_w[13]*d14 + opt_w[14]*d15 + opt_w[15]*d16 + 
                   opt_w[16]*d17 + opt_w[17]*d18 + opt_w[18]*d19 + opt_w[19]*d20 + 
                   opt_w[20]*d21 + opt_w[21]*d22 + opt_w[22]*d23 + opt_w[23]*d24 + 
                   opt_w[24]*d25 + opt_w[25]*d26 + opt_w[26]*d27 + opt_w[27]*d28 + 
                   opt_w[28]*d29 + opt_w[29]*d30 + opt_w[30]*d31 + opt_w[31]*d32 + 
                   opt_w[32]*d33 + opt_w[33]*d34 + opt_w[34]*d35)

    gate_final = 1.0 / (1.0 + np.exp(-opt_k * (r_apex - opt_r0)))
    z_final = z_apex + gate_final * delta_final

    # 5-fold evaluation on calibrated predictions
    r_cal_final = apply_manifold(z_final, zall21_mask)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_aucs = [roc_auc_score(y[va], r_cal_final[va]) for _, va in skf.split(train, y)]
    mean_fold_auc = float(np.mean(fold_aucs))
    std_fold_auc = float(np.std(fold_aucs))
    final_pr_auc = float(average_precision_score(y, r_cal_final))

    print(f"  5-Fold CV Individual: {[round(x, 6) for x in fold_aucs]}", flush=True)
    print(f"  Mean Fold AUC:        {mean_fold_auc:.6f} (+/- {std_fold_auc:.6f})", flush=True)
    print(f"  Pooled PR-AUC:        {final_pr_auc:.6f}", flush=True)
    print("=" * 80, flush=True)

    cv_tag = f"cv{int(round(final_pooled_auc * 1e6))}"
    oof_out_path = OOF_DIR / f"oof_sovereign_{cv_tag}_shield_v21.npy"
    np.save(oof_out_path, z_final)
    print(f"✅ Saved Shield V21 OOF predictions: {oof_out_path}", flush=True)

    vector_names = [
        "d1: TabM vs Dual Neural",
        "d2: ResNet vs FT-Transformer",
        "d3: GB Bag10 vs GB OHK",
        "d4: LGB DigLead L3 vs LGB DigLead L4",
        "d5: Weni RealMLP BPE V2 vs Apex",
        "d6: Stealth Specialist vs Apex",
        "d7: Pseudo LGB vs Apex",
        "d8: RealMLP V3 vs Apex",
        "d9: Exp14 Specialist Delta (normalized)",
        "d10: CatBoost GPU V2 vs Apex",
        "d11: Yekenot TabM PyTabKit vs Apex",
        "d12: Exp7 Neural Margin vs Apex",
        "d13: GBE Bag3 vs GBX Bag5",
        "d14: Bizzi LGB4 vs Apex",
        "d15: Bizzi XGB2 vs Apex",
        "d16: TabM PWL V3 vs Apex",
        "d17: Bizzi GLMBoost vs Bizzi XGB2",
        "d18: TabM PWL V3 vs Bizzi LGB4",
        "d19: LGB Diglead L2 vs LGB Diglead L4",
        "d20: Weni TabM BPE vs TabM PWL V3",
        "d21: EBM Dig Bag vs Apex",
        "d22: RealMLP Dig vs Apex",
        "d23: Interaction d17 x d18",
        "d24: Interaction d18 x d19",
        "d25: RealMLP RawDig vs Apex",
        "d26: TabPFN V4 LGB Tuned vs Apex",
        "d27: Interaction d1 x d26 (First-Party TabM x TabPFN V4 LGB)",
        "d28: Interaction d2 x d25 (ResNet Entity Embeddings x RealMLP RawDig)",
        "d29: MegaYak GLM Cnt vs Apex",
        "d30: Interaction d20 x d21 (Weni TabM BPE x EBM Dig GAM)",
        "d31: Interaction d3 x d26 (Tree Diversity GB Bag10/OHK x TabPFN V4 LGB)",
        "d32: Interaction d5 x d21 (Weni RealMLP BPE x EBM Dig GAM)",
        "d33: Interaction d26 x d2 (TabPFN V4 LGB x ResNet Entity Embeddings)",
        "d34: Nonlinear Tanh d1 x d26 (Bounded TabM x TabPFN V4 LGB)",
        "d35: Nonlinear Rectified d27 - d28 (ReLU(d27) - ReLU(-d28))"
    ]

    out_params = {
        "weights": opt_w,
        "r0": opt_r0,
        "k": opt_k,
        "alpha": opt_alpha,
        "pooled_auc": final_pooled_auc,
        "mean_fold_auc": mean_fold_auc,
        "std_fold_auc": std_fold_auc,
        "pr_auc": final_pr_auc,
        "manifold": "ZALL_21",
        "n_dimensions": 35,
        "vector_names": vector_names
    }

    out_param_path = EXP_DIR / "shield_v21_params.json"
    with open(out_param_path, "w") as f:
        json.dump(out_params, f, indent=2)
    print(f"✅ Saved Shield V21 Parameters: {out_param_path}", flush=True)

if __name__ == "__main__":
    main()
