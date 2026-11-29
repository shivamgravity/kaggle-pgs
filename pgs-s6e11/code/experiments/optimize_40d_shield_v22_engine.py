#!/usr/bin/env python3
"""
================================================================================
Continuous Nelder-Mead Joint Optimization of 40-Dimensional Shield V22 Engine.
Evaluated strictly under Gold-Standard ZALL_21 Manifold (79,988 train accounts).
================================================================================
Basis Dimensions:
  - d1..d35: 35D Basis from Shield V21
  - d36: Cartoonist XGBoost vs Apex (Screened +3.98 pts lift)
  - d37: Monya1 34-Model LM Stack vs Apex (Screened +2.06 pts lift)
  - d38: Interaction Monya LM x First-Party TabM (d_lm x d1) (Screened +1.19 pts lift)
  - d39: Interaction Davut Kursun XGB x TabPFN V4 LGB (d_dk x d26) (Screened +0.50 pts lift)
  - d40: Davut Kursun 10-Bag XGBoost GLM vs Apex (Screened +0.39 pts lift)
Jointly optimizes:
  - 40 continuous directional weights w[0]..w[39]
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
AREEB_DIR = ROOT_DIR / "external_models/areebbb_095794"
PINNED_DIR = ROOT_DIR / "external_models/pinned_inputs"

def main():
    t0 = time.time()
    print("=" * 80, flush=True)
    print("🚀 LAUNCHING 40D CONTINUOUS SHIELD V22 ENGINE OPTIMIZER (ZALL_21)", flush=True)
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
    r_bizzi_glm = (rankdata(b_df["glmboost"].values) - 0.5) / n_train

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
    r_tabpfn = (rankdata(tabpfn_df["is_fraud"].values) - 0.5) / n_train

    oof_my_cnt = np.load(MEGAYAK_DIG_DIR / "oof_glm_cnt.npy")
    r_my_cnt = (rankdata(oof_my_cnt) - 0.5) / n_train

    # Novel V22 Components:
    n30_df = pd.read_csv(AREEB_DIR / "n30_oof.csv").sort_values("id")
    r_xgb_cart = (rankdata(n30_df["xgb_oof"].values) - 0.5) / n_train
    r_lm_monya = (rankdata(n30_df["lm_oof"].values) - 0.5) / n_train

    dk_df = pd.read_csv(PINNED_DIR / "davutkursun_xgb_glm_bag_oof.csv").sort_values("id")
    r_dk = (rankdata(dk_df["pred"].values) - 0.5) / n_train

    print("All component ranks loaded. Constructing 40-dimensional basis functions...", flush=True)

    def build_basis(alpha_val: float):
        def rl(r):
            rs = r ** alpha_val
            rs = np.clip(rs, 1e-7, 1.0 - 1e-7)
            return np.log(rs / (1.0 - rs))

        z_apx = rl(r_apex)
        d = []
        d1 = rl(r_tabm) - rl(r_dual)
        d2 = rl(r_res) - rl(r_ft)
        d3 = rl(r_gb) - rl(r_ohk)
        d4 = rl(r_l3) - rl(r_l4)
        d5 = rl(r_bpe) - z_apx
        d6 = rl(r_stealth) - z_apx
        d7 = rl(r_pseudo) - z_apx
        d8 = rl(r_v3) - z_apx
        d9 = d9_norm
        d10 = rl(r_cb) - z_apx
        d11 = rl(r_yk) - z_apx
        d12 = rl(r_exp7) - z_apx
        d13 = rl(r_gbe) - rl(r_gbx)
        d14 = rl(r_bizzi_lgb4) - z_apx
        d15 = rl(r_bizzi_xgb2) - z_apx
        d16 = rl(r_tabm_pwl) - z_apx
        d17 = rl(r_bizzi_glm) - rl(r_bizzi_xgb2)
        d18 = rl(r_tabm_pwl) - rl(r_bizzi_lgb4)
        d19 = rl(r_lgb_l2) - rl(r_l4)
        d20 = rl(r_weni_tabm_bpe) - rl(r_tabm_pwl)
        d21 = rl(r_ebm_dig) - z_apx
        d22 = rl(r_realmlp_dig) - z_apx

        d23_raw = d17 * d18
        d23 = d23_raw / (np.std(d23_raw) + 1e-7)
        d24_raw = d18 * d19
        d24 = d24_raw / (np.std(d24_raw) + 1e-7)

        d25 = rl(r_realmlp_rawdig) - z_apx
        d26 = rl(r_tabpfn) - z_apx

        d27_raw = d1 * d26
        d27 = d27_raw / (np.std(d27_raw) + 1e-7)
        d28_raw = d2 * d25
        d28 = d28_raw / (np.std(d28_raw) + 1e-7)

        d29 = rl(r_my_cnt) - z_apx

        d30_raw = d20 * d21
        d30 = d30_raw / (np.std(d30_raw) + 1e-7)

        # V21 Dimensions:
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

        # Novel V22 Dimensions:
        # d36: Cartoonist XGBoost vs Apex
        d36_raw = rl(r_xgb_cart) - z_apx
        d36 = d36_raw / (np.std(d36_raw) + 1e-7)

        # d37: Monya1 34M LM Stack vs Apex
        d37_raw = rl(r_lm_monya) - z_apx
        d37 = d37_raw / (np.std(d37_raw) + 1e-7)

        # d38: Interaction Monya LM x First-Party TabM (d_lm x d1)
        d38_raw = d37_raw * d1
        d38 = d38_raw / (np.std(d38_raw) + 1e-7)

        # d39: Interaction Davut Kursun XGB x TabPFN V4 LGB (d_dk x d26)
        d_dk_raw = rl(r_dk) - z_apx
        d39_raw = d_dk_raw * d26
        d39 = d39_raw / (np.std(d39_raw) + 1e-7)

        # d40: Davut Kursun XGB vs Apex
        d40 = d_dk_raw / (np.std(d_dk_raw) + 1e-7)

        d_all = [
            d1, d2, d3, d4, d5, d6, d7, d8, d9, d10,
            d11, d12, d13, d14, d15, d16, d17, d18, d19, d20,
            d21, d22, d23, d24, d25, d26, d27, d28, d29, d30,
            d31, d32, d33, d34, d35, d36, d37, d38, d39, d40
        ]
        assert len(d_all) == 40
        return z_apx, d_all

    # Load V21 optimal parameters as warm start
    with open(EXP_DIR / "shield_v21_params.json", "r") as f:
        p21 = json.load(f)

    w21 = p21["weights"]
    alpha_init = p21["alpha"]
    r0_init = p21["r0"]
    k_init = p21["k"]

    # Initial vector: 40 weights + r0 + k + alpha (43 parameters)
    x0 = np.zeros(43, dtype=np.float64)
    x0[:35] = w21
    # Warm start the 5 new weights from screening
    x0[35] = -0.05  # d36: Cartoonist XGB
    x0[36] = 0.04   # d37: Monya LM
    x0[37] = 0.05   # d38: Monya LM x TabM
    x0[38] = 0.05   # d39: Davut Kursun x TabPFN
    x0[39] = -0.02  # d40: Davut Kursun XGB
    x0[40] = r0_init
    x0[41] = k_init
    x0[42] = alpha_init

    print(f"Warm start parameter vector initialized (dim={len(x0)}).", flush=True)

    # Initial evaluation
    z_apx_init, d_init = build_basis(alpha_init)
    delta_init = sum(x0[i] * d_init[i] for i in range(40))
    gate_init = 1.0 / (1.0 + np.exp(-k_init * (r_apex - r0_init)))
    z_init = z_apx_init + gate_init * delta_init
    init_cal = apply_manifold(z_init, zall21_mask)
    init_auc = roc_auc_score(y, init_cal)
    print(f"Warm Start 40D Shield V22 OOF CV: {init_auc:.6f} (+{(init_auc - 0.9532338) * 1e5:+.2f} pts over V21)", flush=True)

    # Cached basis for Nelder-Mead iterations
    cached_alpha = alpha_init
    cached_z_apx, cached_d = z_apx_init, d_init

    eval_count = 0
    best_loss = -init_auc

    def objective(params):
        nonlocal eval_count, best_loss, cached_alpha, cached_z_apx, cached_d
        eval_count += 1
        w = params[:40]
        cur_r0 = params[40]
        cur_k = params[41]
        cur_alpha = params[42]

        if cur_alpha < 1.0 or cur_alpha > 5.0 or cur_k < 1.0 or cur_k > 60.0 or cur_r0 < 0.0 or cur_r0 > 0.5:
            return 1.0

        if abs(cur_alpha - cached_alpha) > 1e-4:
            cached_alpha = cur_alpha
            cached_z_apx, cached_d = build_basis(cur_alpha)

        delta = sum(w[i] * cached_d[i] for i in range(40))
        gate = 1.0 / (1.0 + np.exp(-cur_k * (r_apex - cur_r0)))
        z_cand = cached_z_apx + gate * delta

        cal = apply_manifold(z_cand, zall21_mask)
        auc = roc_auc_score(y, cal)
        loss = -auc

        if loss < best_loss:
            best_loss = loss
            lift = (-loss - 0.9532338) * 1e5
            print(f"  [Iter {eval_count:4d}] ⭐️ NEW BEST CV: {-loss:.6f} ({lift:+.2f} pts) | r0={cur_r0:.4f}, k={cur_k:.2f}, alpha={cur_alpha:.4f}", flush=True)

        return loss

    print("\nStarting Nelder-Mead Simplex Optimization...", flush=True)
    res = minimize(
        objective,
        x0,
        method="Nelder-Mead",
        options={
            "maxiter": 350,
            "maxfev": 500,
            "disp": True,
            "xatol": 1e-4,
            "fatol": 1e-6
        }
    )

    opt_params = res.x
    opt_w = opt_params[:40]
    opt_r0 = float(opt_params[40])
    opt_k = float(opt_params[41])
    opt_alpha = float(opt_params[42])

    print("\n" + "=" * 80, flush=True)
    print("🏆 OPTIMIZATION COMPLETE!", flush=True)
    print(f"Optimal Alpha: {opt_alpha:.6f} | r0: {opt_r0:.6f} | k: {opt_k:.6f}", flush=True)

    z_apx_final, d_final = build_basis(opt_alpha)
    delta_final = sum(opt_w[i] * d_final[i] for i in range(40))
    gate_final = 1.0 / (1.0 + np.exp(-opt_k * (r_apex - opt_r0)))
    z_final = z_apx_final + gate_final * delta_final

    cal_final = apply_manifold(z_final, zall21_mask)
    final_pooled_auc = float(roc_auc_score(y, cal_final))
    final_pr_auc = float(average_precision_score(y, cal_final))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_aucs = [float(roc_auc_score(y[va], cal_final[va])) for _, va in skf.split(train, y)]
    mean_fold_auc = float(np.mean(fold_aucs))
    std_fold_auc = float(np.std(fold_aucs))

    lift_v21 = (final_pooled_auc - 0.9532338) * 1e5
    lift_v20 = (final_pooled_auc - 0.9532160) * 1e5

    print(f"Pooled OOF ROC-AUC: {final_pooled_auc:.6f} ({lift_v21:+.2f} pts vs V21, {lift_v20:+.2f} pts vs V20)", flush=True)
    print(f"Mean Fold ROC-AUC  : {mean_fold_auc:.6f} (+/- {std_fold_auc:.6f})", flush=True)
    print(f"Fold AUCs          : {[round(x, 6) for x in fold_aucs]}", flush=True)
    print(f"Pooled PR-AUC      : {final_pr_auc:.6f}", flush=True)

    # Save OOF predictions
    oof_filename = f"oof_sovereign_cv{int(final_pooled_auc * 1e6)}_shield_v22.npy"
    np.save(OOF_DIR / oof_filename, cal_final)
    print(f"Saved OOF predictions to {OOF_DIR / oof_filename}", flush=True)

    # Save Shield V22 parameters
    param_data = {
        "weights": [float(x) for x in opt_w],
        "r0": opt_r0,
        "k": opt_k,
        "alpha": opt_alpha,
        "pooled_auc": final_pooled_auc,
        "mean_fold_auc": mean_fold_auc,
        "std_fold_auc": std_fold_auc,
        "pr_auc": final_pr_auc,
        "manifold": "ZALL_21",
        "n_dimensions": 40,
        "fold_aucs": fold_aucs
    }

    param_file = EXP_DIR / "shield_v22_params.json"
    with open(param_file, "w") as f:
        json.dump(param_data, f, indent=2)
    print(f"Saved optimal parameters to {param_file}", flush=True)
    print("=" * 80, flush=True)

if __name__ == "__main__":
    main()
