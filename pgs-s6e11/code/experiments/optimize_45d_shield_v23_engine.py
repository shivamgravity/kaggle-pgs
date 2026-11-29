#!/usr/bin/env python3
"""
================================================================================
Continuous Nelder-Mead Joint Optimization of 45-Dimensional Shield V23 Engine.
Evaluated strictly under Gold-Standard ZALL_21 Manifold (79,988 train accounts).
================================================================================
Basis Dimensions:
  - d1..d40: 40D Basis from Shield V22 (CV = 0.953306)
  - d41: Calibrated Ensemble OOF vs Apex (Screened +3.35 pts lift)
  - d42: Interaction Calibrated OOF x TabPFN V4 LGB (Screened +0.27 pts lift)
  - d43: Interaction Geometric Support Distance x Monya LM Stack (Screened +0.26 pts lift)
  - d44: Interaction Monya LM Stack x TabPFN V4 LGB (Screened +0.22 pts lift)
  - d45: Direct Geometric Support Distance (Screened +0.17 pts lift)

Jointly optimizes:
  - 45 continuous directional weights w[0]..w[44]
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
AREEB99_DIR = ROOT_DIR / "external_models/areebbb_095799"
PINNED_DIR = ROOT_DIR / "external_models/pinned_inputs"

def main():
    t0 = time.time()
    print("=" * 80, flush=True)
    print("🚀 LAUNCHING 45D CONTINUOUS SHIELD V23 ENGINE OPTIMIZER (ZALL_21)", flush=True)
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
    d_exp14 = oof_exp14_delta - float(np.median(oof_exp14_delta))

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

    n30_df = pd.read_csv(AREEB_DIR / "n30_oof.csv").sort_values("id")
    r_xgb = (rankdata(n30_df["xgb_oof"].values) - 0.5) / n_train
    r_lm = (rankdata(n30_df["lm_oof"].values) - 0.5) / n_train
    r_cal = (rankdata(n30_df["calibrated_oof"].values) - 0.5) / n_train

    dk_df = pd.read_csv(PINNED_DIR / "davutkursun_xgb_glm_bag_oof.csv").sort_values("id")
    r_dk = (rankdata(dk_df["pred"].values) - 0.5) / n_train

    # Geometric Support Distance
    support_oof_df = pd.read_csv(AREEB99_DIR / "n29_support_oof.csv").sort_values("id")
    support_dist = support_oof_df["support_distance"].values
    d_tanh_dist = np.tanh(support_dist / 5.0)
    d_tanh_dist_norm = (d_tanh_dist - np.mean(d_tanh_dist)) / (np.std(d_tanh_dist) + 1e-7)

    def rl_asym(r, alpha_val):
        r_scaled = r ** alpha_val
        r_scaled = np.clip(r_scaled, 1e-7, 1.0 - 1e-7)
        return np.log(r_scaled / (1.0 - r_scaled))

    def build_basis(alpha_val):
        z_apx = rl_asym(r_apex, alpha_val)

        d1 = rl_asym(r_tabm, alpha_val) - rl_asym(r_dual, alpha_val)
        d2 = rl_asym(r_res, alpha_val) - rl_asym(r_ft, alpha_val)
        d3 = rl_asym(r_gb, alpha_val) - rl_asym(r_ohk, alpha_val)
        d4 = rl_asym(r_l3, alpha_val) - rl_asym(r_l4, alpha_val)
        d5 = rl_asym(r_bpe, alpha_val) - z_apx
        d6 = rl_asym(r_stealth, alpha_val) - z_apx
        d7 = rl_asym(r_pseudo, alpha_val) - z_apx
        d8 = rl_asym(r_v3, alpha_val) - z_apx
        d9 = d_exp14
        d10 = rl_asym(r_cb, alpha_val) - z_apx
        d11 = rl_asym(r_yk, alpha_val) - z_apx
        d12 = rl_asym(r_exp7, alpha_val) - z_apx
        d13 = rl_asym(r_gbe, alpha_val) - rl_asym(r_gbx, alpha_val)
        d14 = rl_asym(r_bizzi_lgb4, alpha_val) - z_apx
        d15 = rl_asym(r_bizzi_xgb2, alpha_val) - z_apx
        d16 = rl_asym(r_tabm_pwl, alpha_val) - z_apx
        d17 = rl_asym(r_bizzi_glm, alpha_val) - rl_asym(r_bizzi_xgb2, alpha_val)
        d18 = rl_asym(r_tabm_pwl, alpha_val) - rl_asym(r_bizzi_lgb4, alpha_val)
        d19 = rl_asym(r_lgb_l2, alpha_val) - rl_asym(r_l4, alpha_val)
        d20 = rl_asym(r_weni_tabm_bpe, alpha_val) - rl_asym(r_tabm_pwl, alpha_val)
        d21 = rl_asym(r_ebm_dig, alpha_val) - z_apx
        d22 = rl_asym(r_realmlp_dig, alpha_val) - z_apx

        d23_raw = d17 * d18
        d23 = d23_raw / (np.std(d23_raw) + 1e-7)

        d24_raw = d18 * d19
        d24 = d24_raw / (np.std(d24_raw) + 1e-7)

        d25 = rl_asym(r_realmlp_rawdig, alpha_val) - z_apx
        d26 = rl_asym(r_tabpfn, alpha_val) - z_apx

        d27_raw = d1 * d26
        d27 = d27_raw / (np.std(d27_raw) + 1e-7)

        d28_raw = d2 * d25
        d28 = d28_raw / (np.std(d28_raw) + 1e-7)

        d29 = rl_asym(r_my_cnt, alpha_val) - z_apx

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

        # d36..d40 from Shield V22:
        d_xgb = rl_asym(r_xgb, alpha_val) - z_apx
        d36 = d_xgb / (np.std(d_xgb) + 1e-7)

        d_lm = rl_asym(r_lm, alpha_val) - z_apx
        d37 = d_lm / (np.std(d_lm) + 1e-7)

        d38_raw = d_lm * d1
        d38 = d38_raw / (np.std(d38_raw) + 1e-7)

        d_dk = rl_asym(r_dk, alpha_val) - z_apx
        d39_raw = d_dk * d26
        d39 = d39_raw / (np.std(d39_raw) + 1e-7)

        d40 = d_dk / (np.std(d_dk) + 1e-7)

        # d41..d45 for Shield V23:
        d_cal = rl_asym(r_cal, alpha_val) - z_apx
        d41 = d_cal / (np.std(d_cal) + 1e-7)

        d42_raw = d_cal * d26
        d42 = d42_raw / (np.std(d42_raw) + 1e-7)

        d43_raw = d_tanh_dist_norm * d37
        d43 = d43_raw / (np.std(d43_raw) + 1e-7)

        d44_raw = d_lm * d26
        d44 = d44_raw / (np.std(d44_raw) + 1e-7)

        d45 = d_tanh_dist_norm

        dims = [
            d1, d2, d3, d4, d5, d6, d7, d8, d9, d10,
            d11, d12, d13, d14, d15, d16, d17, d18, d19, d20,
            d21, d22, d23, d24, d25, d26, d27, d28, d29, d30,
            d31, d32, d33, d34, d35,
            d36, d37, d38, d39, d40,
            d41, d42, d43, d44, d45
        ]
        return z_apx, dims

    # Load Shield V22 initial solution
    with open(EXP_DIR / "shield_v22_params.json", "r") as f:
        p22 = json.load(f)

    w22_init = np.array(p22["weights"])
    r0_init = float(p22["r0"])
    k_init = float(p22["k"])
    alpha_init = float(p22["alpha"])

    # Warm-start weights for V23: w41=-0.10, w42=+0.05, w43=-0.05, w44=-0.05, w45=+0.05
    w_new = np.array([-0.10, 0.05, -0.05, -0.05, 0.05])
    w_init = np.concatenate([w22_init, w_new])
    assert len(w_init) == 45

    x0 = np.concatenate([w_init, [r0_init, k_init, alpha_init]])

    print(f"Building initial 45D basis with alpha={alpha_init:.4f}...", flush=True)
    z_apx_init, d_init = build_basis(alpha_init)
    delta_init = sum(w_init[i] * d_init[i] for i in range(45))
    gate_init = 1.0 / (1.0 + np.exp(-k_init * (r_apex - r0_init)))
    z_init = z_apx_init + gate_init * delta_init
    cal_init = apply_manifold(z_init, zall21_mask)
    init_auc = roc_auc_score(y, cal_init)
    print(f"Warm Start 45D Shield V23 OOF CV: {init_auc:.6f} (+{(init_auc - 0.95330649) * 1e5:+.2f} pts over V22)", flush=True)

    # Cached basis for Nelder-Mead iterations
    cached_alpha = alpha_init
    cached_z_apx, cached_d = z_apx_init, d_init

    eval_count = 0
    best_loss = -init_auc

    def objective(params):
        nonlocal eval_count, best_loss, cached_alpha, cached_z_apx, cached_d
        eval_count += 1
        w = params[:45]
        cur_r0 = params[45]
        cur_k = params[46]
        cur_alpha = params[47]

        if cur_alpha < 1.0 or cur_alpha > 5.0 or cur_k < 1.0 or cur_k > 60.0 or cur_r0 < 0.0 or cur_r0 > 0.5:
            return 1.0

        if abs(cur_alpha - cached_alpha) > 1e-4:
            cached_alpha = cur_alpha
            cached_z_apx, cached_d = build_basis(cur_alpha)

        delta = sum(w[i] * cached_d[i] for i in range(45))
        gate = 1.0 / (1.0 + np.exp(-cur_k * (r_apex - cur_r0)))
        z_cand = cached_z_apx + gate * delta

        cal = apply_manifold(z_cand, zall21_mask)
        auc = roc_auc_score(y, cal)
        loss = -auc

        if loss < best_loss:
            best_loss = loss
            lift = (-loss - 0.95330649) * 1e5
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
    opt_w = opt_params[:45]
    opt_r0 = float(opt_params[45])
    opt_k = float(opt_params[46])
    opt_alpha = float(opt_params[47])

    print("\n" + "=" * 80, flush=True)
    print("🏆 OPTIMIZATION COMPLETE!", flush=True)
    print(f"Optimal Alpha: {opt_alpha:.6f} | r0: {opt_r0:.6f} | k: {opt_k:.6f}", flush=True)

    z_apx_final, d_final = build_basis(opt_alpha)
    delta_final = sum(opt_w[i] * d_final[i] for i in range(45))
    gate_final = 1.0 / (1.0 + np.exp(-opt_k * (r_apex - opt_r0)))
    z_final = z_apx_final + gate_final * delta_final

    cal_final = apply_manifold(z_final, zall21_mask)
    final_pooled_auc = float(roc_auc_score(y, cal_final))
    final_pr_auc = float(average_precision_score(y, cal_final))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_aucs = [float(roc_auc_score(y[va], cal_final[va])) for _, va in skf.split(train, y)]
    mean_fold_auc = float(np.mean(fold_aucs))
    std_fold_auc = float(np.std(fold_aucs))

    lift_v22 = (final_pooled_auc - 0.95330649) * 1e5
    lift_v21 = (final_pooled_auc - 0.9532338) * 1e5

    print(f"Pooled OOF ROC-AUC: {final_pooled_auc:.6f} ({lift_v22:+.2f} pts vs V22, {lift_v21:+.2f} pts vs V21)", flush=True)
    print(f"Mean Fold ROC-AUC  : {mean_fold_auc:.6f} (+/- {std_fold_auc:.6f})", flush=True)
    print(f"Fold AUCs          : {[round(x, 6) for x in fold_aucs]}", flush=True)
    print(f"Pooled PR-AUC      : {final_pr_auc:.6f}", flush=True)

    # Save OOF predictions
    oof_filename = f"oof_sovereign_cv{int(final_pooled_auc * 1e6)}_shield_v23.npy"
    np.save(OOF_DIR / oof_filename, cal_final)
    print(f"Saved OOF predictions to {OOF_DIR / oof_filename}", flush=True)

    # Save Shield V23 parameters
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
        "n_dimensions": 45,
        "fold_aucs": fold_aucs
    }

    param_file = EXP_DIR / "shield_v23_params.json"
    with open(param_file, "w") as f:
        json.dump(param_data, f, indent=2)
    print(f"Saved optimal parameters to {param_file}", flush=True)
    print("=" * 80, flush=True)

if __name__ == "__main__":
    main()
