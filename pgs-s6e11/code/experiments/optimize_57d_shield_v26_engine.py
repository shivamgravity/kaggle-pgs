#!/usr/bin/env python3
"""
================================================================================
Continuous Nelder-Mead Joint Optimization of 57-Dimensional Shield V26 Engine.
Evaluated strictly under Unified Gold-Standard ZALL_22 Manifold (109,016 train rows).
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
EXT_DIR = ROOT_DIR / "external_models"
ART_DIR = ROOT_DIR / "external_models/artifacts"


def main():
    t0 = time.time()
    print("=" * 80, flush=True)
    print("🚀 LAUNCHING 57D CONTINUOUS SHIELD V26 ENGINE OPTIMIZER (ZALL_22 UNION)", flush=True)
    print("=" * 80, flush=True)

    train = pd.read_csv(DATA_DIR / "train.csv")
    y = train["is_fraud"].values.astype(int)
    n_train = len(y)

    zall22_mask = np.load(EXP_DIR / "zall22_union_train_mask.npy")
    print(f"ZALL_22 Manifold Active: {zall22_mask.sum():,} ({zall22_mask.mean():.2%}) | Frauds: {y[zall22_mask].sum()}", flush=True)

    # Load Shield V25 optimal solution as warm start
    with open(EXP_DIR / "shield_v25_params.json", "r") as f:
        p25 = json.load(f)

    w25 = p25["weights"]
    assert len(w25) == 57, f"Expected 57 weights, got {len(w25)}"
    r0_init = float(p25["r0"])
    k_init = float(p25["k"])
    alpha = float(p25["alpha"])

    def rl_asym(r, alpha_val):
        r_scaled = r ** alpha_val
        r_scaled = np.clip(r_scaled, 1e-7, 1.0 - 1e-7)
        return np.log(r_scaled / (1.0 - r_scaled))

    print("Loading base component rank data...", flush=True)
    oof_apex = np.load(SUB_DIR / "oof_grand_apex_mega_ensemble.npy")
    r_apex = (rankdata(oof_apex) - 0.5) / n_train
    z_apx = rl_asym(r_apex, alpha)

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

    df_tabpfn = pd.read_csv(TABPFN_DIR / "pair_oof_v4_lgb_tuned.csv")
    r_tabpfn = (rankdata(df_tabpfn["is_fraud"].values) - 0.5) / n_train

    oof_my_cnt = np.load(MEGAYAK_DIG_DIR / "oof_glm_cnt.npy")
    r_my_cnt = (rankdata(oof_my_cnt) - 0.5) / n_train

    n30_df = pd.read_csv(AREEB_DIR / "n30_oof.csv").sort_values("id")
    r_xgb = (rankdata(n30_df["xgb_oof"].values) - 0.5) / n_train
    r_lm = (rankdata(n30_df["lm_oof"].values) - 0.5) / n_train
    r_cal = (rankdata(n30_df["calibrated_oof"].values) - 0.5) / n_train

    support_oof_df = pd.read_csv(AREEB99_DIR / "n29_support_oof.csv").sort_values("id")
    support_dist_tr = support_oof_df["support_distance"].values
    d_tanh_dist_tr = np.tanh(support_dist_tr / 5.0)
    d_tanh_dist_norm = (d_tanh_dist_tr - np.mean(d_tanh_dist_tr)) / (np.std(d_tanh_dist_tr) + 1e-7)

    oof_lm7 = np.load(EXT_DIR / "lm7_oof_5fold.npy")
    r_lm7 = (rankdata(oof_lm7) - 0.5) / n_train

    oof_rmlp_allcat = np.load(BANK_DIR / "oof_realmlp_allcat.npy")
    r_rmlp_allcat = (rankdata(oof_rmlp_allcat) - 0.5) / n_train

    oof_bpe_cat3 = np.load(WENI_DIR / "oof_weni_bpe_cat_d3.npy")
    r_bpe_cat3 = (rankdata(oof_bpe_cat3) - 0.5) / n_train

    oof_wide_lm = np.load(ART_DIR / "wide_lm_stack_nested.npy")
    r_wide_lm = (rankdata(oof_wide_lm) - 0.5) / n_train

    oof_bpe_lgb4 = np.load(WENI_DIR / "oof_weni_bpe_lgb_l4.npy")
    r_bpe_lgb4 = (rankdata(oof_bpe_lgb4) - 0.5) / n_train

    df_tpcat = pd.read_csv(TABPFN_DIR / "pair_oof_v4_cat_tuned.csv")
    r_tpcat = (rankdata(df_tpcat["is_fraud"].values) - 0.5) / n_train

    df_tpxgb = pd.read_csv(TABPFN_DIR / "pair_oof_v4_xgb_tuned.csv")
    r_tpxgb = (rankdata(df_tpxgb["is_fraud"].values) - 0.5) / n_train

    # Basis delta construction
    d1 = rl_asym(r_tabm, alpha) - rl_asym(r_dual, alpha)
    d2 = rl_asym(r_res, alpha) - rl_asym(r_ft, alpha)
    d3 = rl_asym(r_gb, alpha) - rl_asym(r_ohk, alpha)
    d4 = rl_asym(r_l3, alpha) - rl_asym(r_l4, alpha)
    d5 = rl_asym(r_bpe, alpha) - z_apx
    d6 = rl_asym(r_stealth, alpha) - z_apx
    d7 = rl_asym(r_pseudo, alpha) - z_apx
    d8 = rl_asym(r_v3, alpha) - z_apx
    d9 = d_exp14
    d10 = rl_asym(r_cb, alpha) - z_apx
    d11 = rl_asym(r_yk, alpha) - z_apx
    d12 = rl_asym(r_exp7, alpha) - z_apx
    d13 = rl_asym(r_gbe, alpha) - rl_asym(r_gbx, alpha)
    d14 = rl_asym(r_bizzi_lgb4, alpha) - z_apx
    d15 = rl_asym(r_bizzi_xgb2, alpha) - z_apx
    d16 = rl_asym(r_tabm_pwl, alpha) - z_apx
    d17 = rl_asym(r_bizzi_glm, alpha) - rl_asym(r_bizzi_xgb2, alpha)
    d18 = rl_asym(r_tabm_pwl, alpha) - rl_asym(r_bizzi_lgb4, alpha)
    d19 = rl_asym(r_lgb_l2, alpha) - rl_asym(r_l4, alpha)
    d20 = rl_asym(r_weni_tabm_bpe, alpha) - rl_asym(r_tabm_pwl, alpha)
    d21 = rl_asym(r_ebm_dig, alpha) - z_apx
    d22 = rl_asym(r_realmlp_dig, alpha) - z_apx
    d23 = (d17 * d18) / (np.std(d17 * d18) + 1e-7)
    d24 = (d18 * d19) / (np.std(d18 * d19) + 1e-7)
    d25 = rl_asym(r_realmlp_rawdig, alpha) - z_apx
    d26 = rl_asym(r_tabpfn, alpha) - z_apx
    d27 = (d1 * d26) / (np.std(d1 * d26) + 1e-7)
    d28 = (d2 * d25) / (np.std(d2 * d25) + 1e-7)
    d29 = rl_asym(r_my_cnt, alpha) - z_apx
    d30 = (d20 * d21) / (np.std(d20 * d21) + 1e-7)
    d31 = (d3 * d26) / (np.std(d3 * d26) + 1e-7)
    d32 = (d5 * d21) / (np.std(d5 * d21) + 1e-7)
    d33 = (d26 * d2) / (np.std(d26 * d2) + 1e-7)
    d34 = (np.tanh(d1) * d26) / (np.std(np.tanh(d1) * d26) + 1e-7)
    d35 = (np.maximum(0, d27) - np.maximum(0, -d28)) / (np.std(np.maximum(0, d27) - np.maximum(0, -d28)) + 1e-7)
    d36 = (rl_asym(r_xgb, alpha) - z_apx) / (np.std(rl_asym(r_xgb, alpha) - z_apx) + 1e-7)
    d_lm = rl_asym(r_lm, alpha) - z_apx
    std_d37 = np.std(d_lm) + 1e-7
    d37 = d_lm / std_d37
    d38 = (d_lm * d1) / (np.std(d_lm * d1) + 1e-7)
    dk_df = pd.read_csv(PINNED_DIR / "davutkursun_xgb_glm_bag_oof.csv").sort_values("id")
    d_dk = rl_asym((rankdata(dk_df["pred"].values)-0.5)/n_train, alpha) - z_apx
    d39 = (d_dk * d26) / (np.std(d_dk * d26) + 1e-7)
    d40 = d_dk / (np.std(d_dk) + 1e-7)
    d_cal = rl_asym(r_cal, alpha) - z_apx
    d41 = d_cal / (np.std(d_cal) + 1e-7)
    d42 = (d_cal * d26) / (np.std(d_cal * d26) + 1e-7)
    d43 = (d_tanh_dist_norm * d37) / (np.std(d_tanh_dist_norm * d37) + 1e-7)
    d44 = (d_lm * d26) / (np.std(d_lm * d26) + 1e-7)
    d45 = d_tanh_dist_norm
    d_lm7 = rl_asym(r_lm7, alpha) - z_apx
    d46 = d_lm7 / (np.std(d_lm7) + 1e-7)
    d47 = (d_tanh_dist_norm * d46) / (np.std(d_tanh_dist_norm * d46) + 1e-7)
    d_rmlp = rl_asym(r_rmlp_allcat, alpha) - z_apx
    d48 = (d_rmlp * d1) / (np.std(d_rmlp * d1) + 1e-7)
    d49 = (d46 * d26) / (np.std(d46 * d26) + 1e-7)
    d_bpe_cat3 = rl_asym(r_bpe_cat3, alpha) - z_apx
    bpe_cat3_norm = d_bpe_cat3 / (np.std(d_bpe_cat3) + 1e-7)
    d50 = (d46 * bpe_cat3_norm) / (np.std(d46 * bpe_cat3_norm) + 1e-7)
    d_wide_lm = rl_asym(r_wide_lm, alpha) - z_apx
    wide_lm_norm = d_wide_lm / (np.std(d_wide_lm) + 1e-7)
    d51 = (wide_lm_norm * d1) / (np.std(wide_lm_norm * d1) + 1e-7)
    gate_upper = 1.0 / (1.0 + np.exp(-30.0 * (r_apex - 0.70)))
    d52 = (gate_upper * d_tanh_dist_norm) / (np.std(gate_upper * d_tanh_dist_norm) + 1e-7)
    d53 = (wide_lm_norm * d_tanh_dist_norm) / (np.std(wide_lm_norm * d_tanh_dist_norm) + 1e-7)
    d54 = wide_lm_norm
    d55 = (rl_asym(r_bpe_lgb4, alpha) - z_apx) / (np.std(rl_asym(r_bpe_lgb4, alpha) - z_apx) + 1e-7)
    d56 = (rl_asym(r_tpcat, alpha) - z_apx) / (np.std(rl_asym(r_tpcat, alpha) - z_apx) + 1e-7)
    tpxgb_norm = (rl_asym(r_tpxgb, alpha) - z_apx) / (np.std(rl_asym(r_tpxgb, alpha) - z_apx) + 1e-7)
    d57 = (d46 * tpxgb_norm) / (np.std(d46 * tpxgb_norm) + 1e-7)

    d_list = [
        d1, d2, d3, d4, d5, d6, d7, d8, d9, d10,
        d11, d12, d13, d14, d15, d16, d17, d18, d19, d20,
        d21, d22, d23, d24, d25, d26, d27, d28, d29, d30,
        d31, d32, d33, d34, d35, d36, d37, d38, d39, d40,
        d41, d42, d43, d44, d45, d46, d47, d48, d49,
        d50, d51, d52, d53, d54, d55, d56, d57
    ]
    assert len(d_list) == 57

    print("Stacking continuous 57D perturbation matrix D...", flush=True)
    D = np.ascontiguousarray(np.column_stack(d_list), dtype=np.float64)

    # Pre-calculate constants for Ultra-Fast Manifold Theorem on ZALL_22
    mask = zall22_mask
    not_mask = ~mask
    n_zero = int(mask.sum())

    y_nm = y[not_mask]
    pos_nm = np.where(y_nm)[0]
    n_pos_nm = len(pos_nm)
    c_nm = n_pos_nm * (n_pos_nm + 1) / 2.0

    n_pos_total = int(y.sum())
    n_neg_total = int(n_train - n_pos_total)
    denom_total = n_pos_total * n_neg_total

    D_nm = np.ascontiguousarray(D[not_mask, :])
    z_apx_nm = z_apx[not_mask]
    r_apex_nm = r_apex[not_mask]
    n_nm = len(y_nm)
    ranks_buffer = np.empty(n_nm, dtype=np.int64)
    arange_nm = np.arange(1, n_nm + 1)

    def evaluate_auc_fast(w, r0_val, k_val):
        delta_nm = D_nm @ w
        gate_nm = 1.0 / (1.0 + np.exp(-k_val * (r_apex_nm - r0_val)))
        z_cand_nm = z_apx_nm + gate_nm * delta_nm

        ord_nm = np.argsort(z_cand_nm)
        ranks_buffer[ord_nm] = arange_nm
        sum_pos = np.sum(ranks_buffer[pos_nm])
        u_nm = sum_pos - c_nm
        total_u = n_pos_total * n_zero + u_nm
        return total_u / denom_total

    init_auc = evaluate_auc_fast(np.array(w25), r0_init, k_init)
    print(f"Initial Pooled CV AUC (ZALL_22 Warm-Start from V25): {init_auc:.6f}", flush=True)

    x0 = np.array(list(w25) + [r0_init, k_init], dtype=np.float64)
    eval_count = 0
    best_loss = -init_auc

    def objective(params):
        nonlocal eval_count, best_loss
        eval_count += 1

        w = params[:57]
        cur_r0 = params[57]
        cur_k = params[58]

        if cur_r0 < 0.01 or cur_r0 > 0.40:
            return 10.0 + abs(cur_r0 - 0.10)
        if cur_k < 1.0 or cur_k > 50.0:
            return 10.0 + abs(cur_k - 19.0)

        auc = evaluate_auc_fast(w, cur_r0, cur_k)
        loss = -auc

        if loss < best_loss:
            best_loss = loss
            lift = (-loss - init_auc) * 1e5
            print(f"  [Iter {eval_count:4d}] ⭐️ NEW BEST CV: {-loss:.6f} ({lift:+.2f} pts vs V25 init) | r0={cur_r0:.4f}, k={cur_k:.2f}", flush=True)

        return loss

    print("\nStarting Accelerated Nelder-Mead Optimization on ZALL_22 (maxiter=350, maxfev=600)...", flush=True)
    res = minimize(
        objective,
        x0,
        method="Nelder-Mead",
        options={
            "maxiter": 350,
            "maxfev": 600,
            "disp": True,
            "xatol": 1e-4,
            "fatol": 1e-7
        }
    )

    opt_params = res.x
    opt_w = opt_params[:57]
    opt_r0 = float(opt_params[57])
    opt_k = float(opt_params[58])
    final_pooled_auc = float(-res.fun)

    print("\n" + "=" * 80)
    print(f"🏆 OPTIMIZATION COMPLETE in {time.time()-t0:.1f}s")
    print(f"  Initial CV (V25 on ZALL_22): {init_auc:.6f}")
    print(f"  Final CV   (V26 Optimized) : {final_pooled_auc:.6f} (+{(final_pooled_auc - init_auc)*1e5:+.2f} pts lift!)")
    print(f"  Optimal r0: {opt_r0:.6f} | Optimal k: {opt_k:.6f}")
    print("=" * 80)

    # Save calibrated V26 parameters
    out_dict = {
        "engine": "Shield_V26_57D_Optimized",
        "manifold": "ZALL_22",
        "manifold_count": int(zall22_mask.sum()),
        "pooled_auc": final_pooled_auc,
        "alpha": alpha,
        "r0": opt_r0,
        "k": opt_k,
        "weights": list(opt_w)
    }
    with open(EXP_DIR / "shield_v26_params.json", "w") as f:
        json.dump(out_dict, f, indent=2)
    print("Saved shield_v26_params.json successfully!")


if __name__ == "__main__":
    main()
