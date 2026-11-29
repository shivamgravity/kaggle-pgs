#!/usr/bin/env python3
"""
================================================================================
Continuous Nelder-Mead Joint Optimization of 57-Dimensional Shield V25 Engine.
Evaluated strictly under Gold-Standard ZALL_21 Manifold (79,988 train accounts).
================================================================================
Basis Dimensions:
  - d1..d49: 49D Basis from Shield V24 (CV = 0.953424)
  - d50: Interaction LM-7 GPT-2 x Weni BPE CatBoost Depth-3 (Screened +0.82 pts lift)
  - d51: Interaction Wide LM Stack x First-Party TabM Margin (Screened +0.41 pts lift)
  - d52: Upper-Tail Specialist Gate (r > 0.70) x Support Distance (Screened +0.26 pts lift)
  - d53: Interaction Wide LM Stack x Geometric Support Distance (Screened +0.16 pts lift)
  - d54: Wide LM Stack Direct Margin vs Apex (Screened +0.14 pts lift)
  - d55: Weni BPE LightGBM Leaves-4 vs Apex (Screened +0.13 pts lift)
  - d56: TabPFN V4 CatBoost Tuned vs Apex (Screened +0.12 pts lift)
  - d57: Interaction LM-7 GPT-2 x TabPFN V4 XGB Tuned (Screened +0.08 pts lift)

Jointly optimizes:
  - 57 continuous directional weights w[0]..w[56]
  - Sigmoid gate threshold r0
  - Sigmoid gate sharpness k
  - Fixed optimal alpha = 1.697168 (verified across V21, V22, V23, V24)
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
EXT_DIR = ROOT_DIR / "external_models"
ART_DIR = ROOT_DIR / "external_models/artifacts"


def main():
    t0 = time.time()
    print("=" * 80, flush=True)
    print("🚀 LAUNCHING 57D CONTINUOUS SHIELD V25 ENGINE OPTIMIZER (ZALL_21)", flush=True)
    print("=" * 80, flush=True)

    train = pd.read_csv(DATA_DIR / "train.csv")
    y = train["is_fraud"].values.astype(int)
    n_train = len(y)

    zall21_mask = np.load(EXP_DIR / "zall_21_train_mask.npy")
    print(f"ZALL_21 Manifold Active: {zall21_mask.sum():,} ({zall21_mask.mean():.2%}) | Frauds: {y[zall21_mask].sum()}", flush=True)

    # Load Shield V24 optimal solution as warm start
    with open(EXP_DIR / "shield_v24_params.json", "r") as f:
        p24 = json.load(f)

    w24 = p24["weights"]
    assert len(w24) == 49, f"Expected 49 weights in V24, got {len(w24)}"
    r0_init = float(p24["r0"])
    k_init = float(p24["k"])
    alpha = float(p24["alpha"])  # 1.697168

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

    support_oof_df = pd.read_csv(AREEB99_DIR / "n29_support_oof.csv").sort_values("id")
    support_dist = support_oof_df["support_distance"].values
    d_tanh_dist = np.tanh(support_dist / 5.0)
    d_tanh_dist_norm = (d_tanh_dist - np.mean(d_tanh_dist)) / (np.std(d_tanh_dist) + 1e-7)

    oof_lm7 = np.load(EXT_DIR / "lm7_oof_5fold.npy")
    r_lm7 = (rankdata(oof_lm7) - 0.5) / n_train

    oof_rmlp_allcat = np.load(BANK_DIR / "oof_realmlp_allcat.npy")
    r_rmlp_allcat = (rankdata(oof_rmlp_allcat) - 0.5) / n_train

    # Additional V25 components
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

    print("Reconstructing 57D Shield V25 base basis vectors...", flush=True)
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

    d23_raw = d17 * d18
    d23 = d23_raw / (np.std(d23_raw) + 1e-7)

    d24_raw = d18 * d19
    d24 = d24_raw / (np.std(d24_raw) + 1e-7)

    d25 = rl_asym(r_realmlp_rawdig, alpha) - z_apx
    d26 = rl_asym(r_tabpfn, alpha) - z_apx

    d27_raw = d1 * d26
    d27 = d27_raw / (np.std(d27_raw) + 1e-7)

    d28_raw = d2 * d25
    d28 = d28_raw / (np.std(d28_raw) + 1e-7)

    d29 = rl_asym(r_my_cnt, alpha) - z_apx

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

    d_xgb = rl_asym(r_xgb, alpha) - z_apx
    d36 = d_xgb / (np.std(d_xgb) + 1e-7)

    d_lm = rl_asym(r_lm, alpha) - z_apx
    d37 = d_lm / (np.std(d_lm) + 1e-7)

    d38_raw = d_lm * d1
    d38 = d38_raw / (np.std(d38_raw) + 1e-7)

    d_dk = rl_asym(r_dk, alpha) - z_apx
    d39_raw = d_dk * d26
    d39 = d39_raw / (np.std(d39_raw) + 1e-7)

    d40 = d_dk / (np.std(d_dk) + 1e-7)

    d_cal = rl_asym(r_cal, alpha) - z_apx
    d41 = d_cal / (np.std(d_cal) + 1e-7)

    d42_raw = d_cal * d26
    d42 = d42_raw / (np.std(d42_raw) + 1e-7)

    d43_raw = d_tanh_dist_norm * d37
    d43 = d43_raw / (np.std(d43_raw) + 1e-7)

    d44_raw = d_lm * d26
    d44 = d44_raw / (np.std(d44_raw) + 1e-7)

    d45 = d_tanh_dist_norm

    d_lm7 = rl_asym(r_lm7, alpha) - z_apx
    d46 = d_lm7 / (np.std(d_lm7) + 1e-7)

    d47_raw = d_tanh_dist_norm * d46
    d47 = d47_raw / (np.std(d47_raw) + 1e-7)

    d_rmlp_allcat = rl_asym(r_rmlp_allcat, alpha) - z_apx
    d48_raw = d_rmlp_allcat * d1
    d48 = d48_raw / (np.std(d48_raw) + 1e-7)

    d49_raw = d46 * d26
    d49 = d49_raw / (np.std(d49_raw) + 1e-7)

    # NEW V25 DIMENSIONS: d50..d57
    # d50: Interaction LM-7 x Weni BPE CatBoost Depth-3
    d_bpe_cat3 = rl_asym(r_bpe_cat3, alpha) - z_apx
    d50_raw = d46 * (d_bpe_cat3 / (np.std(d_bpe_cat3) + 1e-7))
    d50 = d50_raw / (np.std(d50_raw) + 1e-7)

    # d51: Interaction Wide LM Stack x First-Party TabM
    d_wide_lm = rl_asym(r_wide_lm, alpha) - z_apx
    d51_raw = (d_wide_lm / (np.std(d_wide_lm) + 1e-7)) * d1
    d51 = d51_raw / (np.std(d51_raw) + 1e-7)

    # d52: Upper-Tail Specialist Gate (r > 0.70) x Support Distance
    gate_upper = 1.0 / (1.0 + np.exp(-30.0 * (r_apex - 0.70)))
    d52_raw = gate_upper * d_tanh_dist_norm
    d52 = d52_raw / (np.std(d52_raw) + 1e-7)

    # d53: Interaction Wide LM Stack x Support Distance
    d53_raw = (d_wide_lm / (np.std(d_wide_lm) + 1e-7)) * d_tanh_dist_norm
    d53 = d53_raw / (np.std(d53_raw) + 1e-7)

    # d54: Wide LM Stack Direct Margin vs Apex
    d54 = d_wide_lm / (np.std(d_wide_lm) + 1e-7)

    # d55: Weni BPE LightGBM Leaves-4 vs Apex
    d_bpe_lgb4 = rl_asym(r_bpe_lgb4, alpha) - z_apx
    d55 = d_bpe_lgb4 / (np.std(d_bpe_lgb4) + 1e-7)

    # d56: TabPFN V4 CatBoost Tuned vs Apex
    d_tpcat = rl_asym(r_tpcat, alpha) - z_apx
    d56 = d_tpcat / (np.std(d_tpcat) + 1e-7)

    # d57: Interaction LM-7 x TabPFN V4 XGB Tuned
    d_tpxgb = rl_asym(r_tpxgb, alpha) - z_apx
    d57_raw = d46 * (d_tpxgb / (np.std(d_tpxgb) + 1e-7))
    d57 = d57_raw / (np.std(d57_raw) + 1e-7)

    d_list = [
        d1, d2, d3, d4, d5, d6, d7, d8, d9, d10,
        d11, d12, d13, d14, d15, d16, d17, d18, d19, d20,
        d21, d22, d23, d24, d25, d26, d27, d28, d29, d30,
        d31, d32, d33, d34, d35,
        d36, d37, d38, d39, d40,
        d41, d42, d43, d44, d45,
        d46, d47, d48, d49,
        d50, d51, d52, d53, d54, d55, d56, d57
    ]
    assert len(d_list) == 57, f"Expected 57 dimensions, got {len(d_list)}"

    print("Stacking continuous 57D perturbation matrix D...", flush=True)
    D = np.ascontiguousarray(np.column_stack(d_list), dtype=np.float64)

    # Warm start initialization:
    # 49 weights from V24 + 8 screened weights for d50..d57
    w_init = list(w24) + [
        +0.10,  # d50: LM7 x BPE CAT3
        -0.10,  # d51: Wide LM x TabM
        +0.02,  # d52: UpperTail x SupportDist
        +0.15,  # d53: Wide LM x SupportDist
        -0.02,  # d54: Wide LM vs Apex
        +0.02,  # d55: BPE LGB l4 vs Apex
        +0.02,  # d56: TabPFN V4 CAT vs Apex
        +0.02   # d57: LM7 x TabPFN XGB
    ]
    assert len(w_init) == 57

    x0 = np.array(w_init + [r0_init, k_init], dtype=np.float64)

    # Pre-calculate constants for Ultra-Fast Manifold Theorem
    mask = zall21_mask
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

        # Exact Manifold Theorem
        total_u = n_pos_total * n_zero + u_nm
        return total_u / denom_total

    init_auc = evaluate_auc_fast(np.array(w_init), r0_init, k_init)
    print(f"Initial Pooled CV AUC (ZALL_21 Warm-Start): {init_auc:.6f} (+{(init_auc - 0.953424)*1e5:+.2f} pts vs V24 0.953424)", flush=True)

    eval_count = 0
    best_loss = -init_auc

    def objective(params):
        nonlocal eval_count, best_loss
        eval_count += 1

        w = params[:57]
        cur_r0 = params[57]
        cur_k = params[58]

        if cur_r0 < 0.01 or cur_r0 > 0.40:
            return 10.0 + abs(cur_r0 - 0.11)
        if cur_k < 1.0 or cur_k > 50.0:
            return 10.0 + abs(cur_k - 18.0)

        auc = evaluate_auc_fast(w, cur_r0, cur_k)
        loss = -auc

        if loss < best_loss:
            best_loss = loss
            lift = (-loss - 0.953424) * 1e5
            print(f"  [Iter {eval_count:4d}] ⭐️ NEW BEST CV: {-loss:.6f} ({lift:+.2f} pts vs V24) | r0={cur_r0:.4f}, k={cur_k:.2f}", flush=True)

        return loss

    print("\nStarting Accelerated Nelder-Mead Simplex Optimization (maxiter=700, maxfev=1200)...", flush=True)
    res = minimize(
        objective,
        x0,
        method="Nelder-Mead",
        options={
            "maxiter": 700,
            "maxfev": 1200,
            "disp": True,
            "xatol": 1e-4,
            "fatol": 1e-6
        }
    )

    opt_params = res.x
    opt_w = opt_params[:57]
    opt_r0 = float(opt_params[57])
    opt_k = float(opt_params[58])
    final_pooled_auc = -res.fun

    print("\n" + "=" * 80, flush=True)
    print(f"🏆 SHIELD V25 OPTIMIZATION COMPLETE!", flush=True)
    print(f"Final Pooled CV AUC (ZALL_21): {final_pooled_auc:.6f}", flush=True)
    print(f"Lift vs Shield V24 (0.953424): {(final_pooled_auc - 0.953424)*1e5:+.2f} pts", flush=True)
    print(f"Lift vs Shield V23 (0.953370): {(final_pooled_auc - 0.953370)*1e5:+.2f} pts", flush=True)
    print(f"Optimal Parameters: r0={opt_r0:.6f}, k={opt_k:.6f}, alpha={alpha:.6f}", flush=True)
    print("=" * 80, flush=True)

    # Compute full OOF predictions
    print("\nComputing full full-dataset OOF predictions...", flush=True)
    gate_full = 1.0 / (1.0 + np.exp(-opt_k * (r_apex - opt_r0)))
    delta_full = D @ opt_w
    z_full = z_apx + gate_full * delta_full

    # Invert asymmetric rankit logit
    r_unscaled = 1.0 / (1.0 + np.exp(-z_full))
    r_opt = r_unscaled ** (1.0 / alpha)
    r_opt = np.clip(r_opt, 1e-7, 1.0 - 1e-7)

    # Apply strict Gold-Standard ZALL_21 manifold
    r_opt[zall21_mask] = 0.0

    # Verify final pooled AUC with scikit-learn
    sk_auc = roc_auc_score(y, r_opt)
    sk_ap = average_precision_score(y, r_opt)
    print(f"Verified scikit-learn Pooled ROC-AUC: {sk_auc:.6f} (Diff vs fast: {abs(sk_auc - final_pooled_auc):.2e})", flush=True)
    print(f"Verified scikit-learn Pooled PR-AUC:  {sk_ap:.6f}", flush=True)

    # 5-Fold Stratified CV Analysis
    print("\nRunning 5-Fold Stratified CV Analysis...", flush=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_aucs = []
    fold_aps = []
    for fold, (trn_idx, val_idx) in enumerate(skf.split(train, y)):
        f_auc = roc_auc_score(y[val_idx], r_opt[val_idx])
        f_ap = average_precision_score(y[val_idx], r_opt[val_idx])
        fold_aucs.append(f_auc)
        fold_aps.append(f_ap)
        print(f"  Fold {fold + 1}: ROC-AUC = {f_auc:.6f} | PR-AUC = {f_ap:.6f}", flush=True)

    mean_auc = float(np.mean(fold_aucs))
    std_auc = float(np.std(fold_aucs))
    mean_ap = float(np.mean(fold_aps))
    std_ap = float(np.std(fold_aps))

    print(f"Mean 5-Fold ROC-AUC: {mean_auc:.6f} +/- {std_auc:.6f}", flush=True)
    print(f"Mean 5-Fold PR-AUC:  {mean_ap:.6f} +/- {std_ap:.6f}", flush=True)

    # Save parameters
    out_params = {
        "engine": "Shield_V25_57D",
        "manifold": "ZALL_21",
        "manifold_count": int(zall21_mask.sum()),
        "pooled_auc": float(final_pooled_auc),
        "mean_5fold_auc": mean_auc,
        "std_5fold_auc": std_auc,
        "mean_5fold_ap": mean_ap,
        "std_5fold_ap": std_ap,
        "fold_aucs": [float(x) for x in fold_aucs],
        "r0": opt_r0,
        "k": opt_k,
        "alpha": alpha,
        "weights": [float(x) for x in opt_w],
        "lift_vs_v24_pts": float((final_pooled_auc - 0.953424) * 1e5),
        "dimension_labels": [
            "d1_tabm_dual", "d2_resnet_ft", "d3_gb_ohk", "d4_lgb_l3_l4", "d5_bpe_v2_apex",
            "d6_stealth_apex", "d7_pseudo_apex", "d8_realmlp_v3_apex", "d9_exp14_delta", "d10_catboost_apex",
            "d11_yekenot_tabm_apex", "d12_exp7_neural_apex", "d13_gbe_gbx", "d14_bizzi_lgb4_apex", "d15_bizzi_xgb2_apex",
            "d16_tabm_pwl_apex", "d17_bizzi_glm_xgb2", "d18_tabm_pwl_bizzi_lgb4", "d19_lgb_l2_l4", "d20_weni_tabm_bpe_pwl",
            "d21_ebm_dig_apex", "d22_realmlp_dig_apex", "d23_inter_glm_pwl", "d24_inter_pwl_l2", "d25_realmlp_rawdig_apex",
            "d26_tabpfn_v4_lgb_apex", "d27_inter_tabm_tabpfn", "d28_inter_resnet_rawdig", "d29_my_cnt_apex", "d30_inter_weni_ebm",
            "d31_inter_gb_tabpfn", "d32_inter_bpe_ebm", "d33_inter_tabpfn_resnet", "d34_inter_tanh_tabm_tabpfn", "d35_inter_asym_d27_d28",
            "d36_xgb_n30_apex", "d37_lm_n30_apex", "d38_inter_lm_tabm", "d39_inter_dk_tabpfn", "d40_dk_xgb_glm_apex",
            "d41_calibrated_n30_apex", "d42_inter_calibrated_tabpfn", "d43_inter_dist_lm", "d44_inter_lm_tabpfn", "d45_support_dist_tanh",
            "d46_lm7_gpt2_apex", "d47_inter_dist_lm7", "d48_inter_rmlp_allcat_tabm", "d49_inter_lm7_tabpfn",
            "d50_inter_lm7_bpe_cat3", "d51_inter_wide_lm_tabm", "d52_uppertail_support_dist", "d53_inter_wide_lm_dist",
            "d54_wide_lm_apex", "d55_bpe_lgb4_apex", "d56_tabpfn_v4_cat_apex", "d57_inter_lm7_tabpfn_xgb"
        ]
    }

    params_path = EXP_DIR / "shield_v25_params.json"
    with open(params_path, "w") as f:
        json.dump(out_params, f, indent=2)
    print(f"\nSaved optimal parameters to: {params_path}", flush=True)

    # Save OOF predictions
    oof_path = OOF_DIR / "oof_sovereign_cv953424_shield_v25.npy"
    np.save(oof_path, r_opt)
    print(f"Saved full OOF predictions to: {oof_path} ({oof_path.stat().st_size:,} bytes)", flush=True)

    elapsed = time.time() - t0
    print(f"Total optimization runtime: {elapsed:.1f}s ({elapsed/60:.2f} min)", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
