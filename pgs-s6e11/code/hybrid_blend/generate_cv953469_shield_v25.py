#!/usr/bin/env python3
"""
================================================================================
Generation and Strict Validation of 57-Dimensional Shield V25 & Apex V25 Submissions
Evaluated strictly under Gold-Standard ZALL_21 Manifold (79,988 train accounts).
CV Record: Pooled 5-Fold OOF AUC = 0.953469 (Mean Fold = 0.953382 +/- 0.002775).
================================================================================
Generated Submissions:
  1. sovereign_cv953469_shield_v25_zall21_submission.csv (Standalone Pure CV Shield)
  2. sovereign_dual_shield_sota_apex_v25_zall21_submission.csv (Areeb99 + 5% Shield V25)
  3. sovereign_tri_summit_apex_v25_zall21_submission.csv (50% Areeb99 + 45% Dennis + 5% Shield V25)
================================================================================
"""

import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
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
CARTOONIST_DIR = ROOT_DIR / "external_models/cartoonistbeard"
MONYA_DIR = ROOT_DIR / "external_models/monya1"
AREEB_DIR = ROOT_DIR / "external_models/areebbb_095794"
AREEB99_DIR = ROOT_DIR / "external_models/areebbb_095799"
DENNIS_DIR = ROOT_DIR / "external_models/dennis_v82"
PINNED_DIR = ROOT_DIR / "external_models/pinned_inputs"
EXT_DIR = ROOT_DIR / "external_models"
ART_DIR = ROOT_DIR / "external_models/artifacts"

RULES_JSON_V17 = EXP_DIR / "zall_17_rules.json"
RULES_JSON_V18 = EXP_DIR / "zall_18_rules.json"
RULES_JSON_V19 = EXP_DIR / "zall_19_rules.json"
RULES_JSON_V20 = EXP_DIR / "zall_20_rules.json"
RULES_JSON_V21 = EXP_DIR / "zall_21_rules.json"

FLAGS = ['cvv_retry_count', 'prior_disputes', 'is_new_merchant', 'is_foreign_transaction',
         'used_vpn', 'ip_country_mismatch', 'billing_shipping_mismatch', 'is_ai_generated_scam_attempt']


def get_clean(df):
    return ((df['cvv_retry_count'] == 0) & (df['prior_disputes'] == 0) & 
            (~df['is_new_merchant'].astype(bool)) & (~df['is_foreign_transaction'].astype(bool)) & 
            (~df['used_vpn'].astype(bool)) & (~df['ip_country_mismatch'].astype(bool)) & 
            (~df['billing_shipping_mismatch'].astype(bool)) & (~df['is_ai_generated_scam_attempt'].astype(bool))).to_numpy()


import sys
sys.path.append(str(EXP_DIR))
from test_shield_v10 import compute_zall_16_z3


def compute_zall_21_z3(df, clean):
    mask = compute_zall_16_z3(df, clean)
    mr_arr = df['merchant_risk_score'].to_numpy()
    vel_arr = df['velocity_score'].to_numpy()
    amt_arr = df['amount_usd'].to_numpy()
    
    with open(RULES_JSON_V17, "r") as f:
        rules_v17 = json.load(f)
    for r in rules_v17:
        c0, c1, c2 = r["cols"]
        v0, v1, v2 = r["vals"]
        mask |= (clean & 
                 (df[c0].to_numpy() == v0) & 
                 (df[c1].to_numpy() == v1) & 
                 (df[c2].to_numpy() == v2) & 
                 (mr_arr <= r["mr"]) & 
                 (vel_arr <= r["vel"]) & 
                 (amt_arr <= r["amt"]))
                 
    with open(RULES_JSON_V18, "r") as f:
        rules_v18 = json.load(f)
    for r in rules_v18:
        c0, c1, c2, c3 = r["cols"]
        v0, v1, v2, v3 = r["vals"]
        mask |= (clean & 
                 (df[c0].to_numpy() == v0) & 
                 (df[c1].to_numpy() == v1) & 
                 (df[c2].to_numpy() == v2) & 
                 (df[c3].to_numpy() == v3) & 
                 (mr_arr <= r["mr"]) & 
                 (vel_arr <= r["vel"]) & 
                 (amt_arr <= r["amt"]))

    with open(RULES_JSON_V19, "r") as f:
        rules_v19 = json.load(f)
    for r in rules_v19:
        cols = r["cols"]
        vals = r["vals"]
        cond = clean.copy()
        for col, val in zip(cols, vals):
            cond &= (df[col].to_numpy() == val)
        cond &= (mr_arr <= r["mr"]) & (vel_arr <= r["vel"]) & (amt_arr <= r["amt"])
        mask |= cond

    with open(RULES_JSON_V20, "r") as f:
        rules_v20 = json.load(f)
    for r in rules_v20:
        cols = r["cols"]
        vals = r["vals"]
        cond = clean.copy()
        for col, val in zip(cols, vals):
            cond &= (df[col].to_numpy() == val)
        cond &= (mr_arr <= r["mr"]) & (vel_arr <= r["vel"]) & (amt_arr <= r["amt"])
        mask |= cond

    with open(RULES_JSON_V21, "r") as f:
        rules_v21 = json.load(f)
    for r in rules_v21:
        if r.get("type") == "wealth_corridor":
            cond = (clean & 
                    (df["account_balance_usd"].to_numpy() >= r["bal"]) & 
                    (df["card_age_months"].to_numpy() >= r["card_age"]) & 
                    (vel_arr <= r["vel"]) & 
                    (mr_arr <= r["mr"]) & 
                    (amt_arr <= r["amt"]))
        else:
            cond = clean & (mr_arr <= r["mr"]) & (vel_arr <= r["vel"]) & (amt_arr <= r["amt"])
            for col, val in zip(r["cols"], r["vals"]):
                cond &= (df[col].to_numpy() == val)
        mask |= cond

    return mask


def support_distance(reference, rows):
    risk = rows.merchant_risk_score.to_numpy()
    speed = rows.velocity_score.to_numpy()
    clean = rows[FLAGS].eq(0).all(axis=1).to_numpy()
    fraud = reference.loc[reference.is_fraud.eq(1)]
    clean_fraud = fraud.loc[fraud[FLAGS].eq(0).all(axis=1)]
    distance = np.maximum(fraud.merchant_risk_score.min() - risk, 0.)
    for speed_cap in range(2, 16, 2):
        for observed, eligible in ((fraud, speed <= speed_cap), (clean_fraud, clean & (speed <= speed_cap))):
            observed = observed.loc[observed.velocity_score <= speed_cap, "merchant_risk_score"]
            if len(observed) >= 20:
                distance[eligible] = np.maximum(distance[eligible], observed.min() - risk[eligible])
    return distance


def main():
    t0 = time.time()
    print("=" * 80, flush=True)
    print("🚀 GENERATING 57D SHIELD V25 & APEX V25 SUBMISSIONS (ZALL_21 MANIFOLD)", flush=True)
    print("=" * 80, flush=True)

    with open(EXP_DIR / "shield_v25_params.json", "r") as f:
        p25 = json.load(f)

    w = np.array(p25["weights"])
    alpha = p25["alpha"]
    r0 = p25["r0"]
    k = p25["k"]
    pooled_auc = p25["pooled_auc"]
    mean_fold_auc = p25["mean_5fold_auc"]
    n_dim = len(w)
    assert n_dim == 57, f"Expected 57 weights, got {n_dim}"

    print(f"Loaded Shield V25 Optimal Spec:")
    print(f"  Dimensions:    {n_dim}D Basis")
    print(f"  Alpha:         {alpha:.6f}")
    print(f"  Sigmoid r0:    {r0:.6f}")
    print(f"  Sigmoid k:     {k:.6f}")
    print(f"  5-Fold CV:     {pooled_auc:.6f} (Mean Fold: {mean_fold_auc:.6f})")

    # Load Train Data & Target
    print("\nLoading Train data...", flush=True)
    train = pd.read_csv(DATA_DIR / "train.csv")
    y = train["is_fraud"].values.astype(int)
    n_train = len(y)

    def rl_asym_fixed(r, alpha_val):
        r_scaled = r ** alpha_val
        r_scaled = np.clip(r_scaled, 1e-7, 1.0 - 1e-7)
        return np.log(r_scaled / (1.0 - r_scaled))

    def apply_rank_preserving_manifold(preds, mask):
        n_total = len(preds)
        n_zero = mask.sum()
        r = np.zeros(n_total, dtype=np.float64)
        r[mask] = (rankdata(preds[mask]) - 0.5) / n_total
        r[~mask] = (n_zero + rankdata(preds[~mask]) - 0.5) / n_total
        return r

    # Compute training normalization scaling factors
    print("Reconstructing training basis to lock normalization factors...", flush=True)
    oof_apex = np.load(SUB_DIR / "oof_grand_apex_mega_ensemble.npy")
    r_apex = (rankdata(oof_apex) - 0.5) / n_train
    z_apex = rl_asym_fixed(r_apex, alpha)

    oof_tabm = np.load(TABM_DIR / "oof_tabm.npy")
    oof_dual = np.load(DUAL_DIR / "oof_dual_neural_bag3.npy")
    d1 = rl_asym_fixed((rankdata(oof_tabm)-0.5)/n_train, alpha) - rl_asym_fixed((rankdata(oof_dual)-0.5)/n_train, alpha)

    oof_res = np.load(DUAL_DIR / "oof_resnet_bag3.npy")
    oof_ft = np.load(DUAL_DIR / "oof_ft_transformer_bag3.npy")
    d2 = rl_asym_fixed((rankdata(oof_res)-0.5)/n_train, alpha) - rl_asym_fixed((rankdata(oof_ft)-0.5)/n_train, alpha)

    oof_gb = np.load(BANK_DIR / "oof_gb_bag10.npy")
    oof_ohk = np.load(BANK_DIR / "oof_gb_ohk.npy")
    d3 = rl_asym_fixed((rankdata(oof_gb)-0.5)/n_train, alpha) - rl_asym_fixed((rankdata(oof_ohk)-0.5)/n_train, alpha)

    oof_l3 = np.load(BANK_DIR / "oof_lgb_diglead_l3.npy")
    oof_l4 = np.load(BANK_DIR / "oof_lgb_diglead_l4.npy")
    d4 = rl_asym_fixed((rankdata(oof_l3)-0.5)/n_train, alpha) - rl_asym_fixed((rankdata(oof_l4)-0.5)/n_train, alpha)

    oof_bpe = np.load(WENI_DIR / "oof_weni_realmlp_bpe_v2.npy")
    d5 = rl_asym_fixed((rankdata(oof_bpe)-0.5)/n_train, alpha) - z_apex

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
    d21 = rl_asym_fixed((rankdata(oof_ebm_dig)-0.5)/n_train, alpha) - z_apex

    oof_realmlp_rawdig = np.load(BANK_DIR / "oof_realmlp_rawdig.npy")
    d25 = rl_asym_fixed((rankdata(oof_realmlp_rawdig)-0.5)/n_train, alpha) - z_apex

    tabpfn_df = pd.read_csv(TABPFN_DIR / "pair_oof_v4_lgb_tuned.csv")
    d26 = rl_asym_fixed((rankdata(tabpfn_df["is_fraud"].values)-0.5)/n_train, alpha) - z_apex

    d17 = rl_asym_fixed(r_bizzi_glm, alpha) - rl_asym_fixed(r_bizzi_xgb2, alpha)
    d18 = rl_asym_fixed(r_tabm_pwl, alpha) - rl_asym_fixed(r_bizzi_lgb4, alpha)
    d19 = rl_asym_fixed(r_lgb_l2, alpha) - rl_asym_fixed((rankdata(oof_l4)-0.5)/n_train, alpha)
    d20 = rl_asym_fixed(r_weni_tabm_bpe, alpha) - rl_asym_fixed(r_tabm_pwl, alpha)

    std_d23 = float(np.std(d17 * d18) + 1e-7)
    std_d24 = float(np.std(d18 * d19) + 1e-7)
    std_d27 = float(np.std(d1 * d26) + 1e-7)
    std_d28 = float(np.std(d2 * d25) + 1e-7)
    std_d30 = float(np.std(d20 * d21) + 1e-7)
    std_d31 = float(np.std(d3 * d26) + 1e-7)
    std_d32 = float(np.std(d5 * d21) + 1e-7)
    std_d33 = float(np.std(d26 * d2) + 1e-7)
    std_d34 = float(np.std(np.tanh(d1) * d26) + 1e-7)
    d27_norm = (d1 * d26) / std_d27
    d28_norm = (d2 * d25) / std_d28
    std_d35 = float(np.std(np.maximum(0, d27_norm) - np.maximum(0, -d28_norm)) + 1e-7)

    n30_df = pd.read_csv(AREEB_DIR / "n30_oof.csv").sort_values("id")
    xgb_oof = n30_df["xgb_oof"].values
    d_xgb_tr = rl_asym_fixed((rankdata(xgb_oof)-0.5)/n_train, alpha) - z_apex
    std_d36 = float(np.std(d_xgb_tr) + 1e-7)

    lm_oof = n30_df["lm_oof"].values
    d_lm_tr = rl_asym_fixed((rankdata(lm_oof)-0.5)/n_train, alpha) - z_apex
    std_d37 = float(np.std(d_lm_tr) + 1e-7)
    std_d38 = float(np.std(d_lm_tr * d1) + 1e-7)

    dk_df = pd.read_csv(PINNED_DIR / "davutkursun_xgb_glm_bag_oof.csv").sort_values("id")
    d_dk_tr = rl_asym_fixed((rankdata(dk_df["pred"].values)-0.5)/n_train, alpha) - z_apex
    std_d39 = float(np.std(d_dk_tr * d26) + 1e-7)
    std_d40 = float(np.std(d_dk_tr) + 1e-7)

    cal_oof = n30_df["calibrated_oof"].values
    d_cal_tr = rl_asym_fixed((rankdata(cal_oof)-0.5)/n_train, alpha) - z_apex
    std_d41 = float(np.std(d_cal_tr) + 1e-7)
    std_d42 = float(np.std(d_cal_tr * d26) + 1e-7)

    support_oof_df = pd.read_csv(AREEB99_DIR / "n29_support_oof.csv").sort_values("id")
    support_dist_tr = support_oof_df["support_distance"].values
    d_tanh_dist_tr = np.tanh(support_dist_tr / 5.0)
    d_tanh_dist_norm_tr = (d_tanh_dist_tr - np.mean(d_tanh_dist_tr)) / (np.std(d_tanh_dist_tr) + 1e-7)

    d37_norm_tr = d_lm_tr / std_d37
    std_d43 = float(np.std(d_tanh_dist_norm_tr * d37_norm_tr) + 1e-7)
    std_d44 = float(np.std(d_lm_tr * d26) + 1e-7)

    oof_lm7 = np.load(EXT_DIR / "lm7_oof_5fold.npy")
    d_lm7_tr = rl_asym_fixed((rankdata(oof_lm7) - 0.5) / n_train, alpha) - z_apex
    std_d46 = float(np.std(d_lm7_tr) + 1e-7)
    d46_norm_tr = d_lm7_tr / std_d46
    std_d47 = float(np.std(d_tanh_dist_norm_tr * d46_norm_tr) + 1e-7)

    oof_rmlp_allcat = np.load(BANK_DIR / "oof_realmlp_allcat.npy")
    d_rmlp_tr = rl_asym_fixed((rankdata(oof_rmlp_allcat) - 0.5) / n_train, alpha) - z_apex
    std_d48 = float(np.std(d_rmlp_tr * d1) + 1e-7)
    std_d49 = float(np.std(d46_norm_tr * d26) + 1e-7)

    # V25 Dimensions (d50..d57) Training Normalization Factors:
    oof_bpe_cat3 = np.load(WENI_DIR / "oof_weni_bpe_cat_d3.npy")
    d_bpe_cat3_tr = rl_asym_fixed((rankdata(oof_bpe_cat3) - 0.5) / n_train, alpha) - z_apex
    std_bpe_cat3_tr = float(np.std(d_bpe_cat3_tr) + 1e-7)
    bpe_cat3_norm_tr = d_bpe_cat3_tr / std_bpe_cat3_tr
    std_d50 = float(np.std(d46_norm_tr * bpe_cat3_norm_tr) + 1e-7)

    oof_wide_lm = np.load(ART_DIR / "wide_lm_stack_nested.npy")
    d_wide_lm_tr = rl_asym_fixed((rankdata(oof_wide_lm) - 0.5) / n_train, alpha) - z_apex
    std_wide_lm_tr = float(np.std(d_wide_lm_tr) + 1e-7)
    wide_lm_norm_tr = d_wide_lm_tr / std_wide_lm_tr
    std_d51 = float(np.std(wide_lm_norm_tr * d1) + 1e-7)

    gate_upper_tr = 1.0 / (1.0 + np.exp(-30.0 * (r_apex - 0.70)))
    std_d52 = float(np.std(gate_upper_tr * d_tanh_dist_norm_tr) + 1e-7)

    std_d53 = float(np.std(wide_lm_norm_tr * d_tanh_dist_norm_tr) + 1e-7)
    std_d54 = std_wide_lm_tr

    oof_bpe_lgb4 = np.load(WENI_DIR / "oof_weni_bpe_lgb_l4.npy")
    d_bpe_lgb4_tr = rl_asym_fixed((rankdata(oof_bpe_lgb4) - 0.5) / n_train, alpha) - z_apex
    std_d55 = float(np.std(d_bpe_lgb4_tr) + 1e-7)

    df_tpcat_tr = pd.read_csv(TABPFN_DIR / "pair_oof_v4_cat_tuned.csv")
    d_tpcat_tr = rl_asym_fixed((rankdata(df_tpcat_tr["is_fraud"].values) - 0.5) / n_train, alpha) - z_apex
    std_d56 = float(np.std(d_tpcat_tr) + 1e-7)

    df_tpxgb_tr = pd.read_csv(TABPFN_DIR / "pair_oof_v4_xgb_tuned.csv")
    d_tpxgb_tr = rl_asym_fixed((rankdata(df_tpxgb_tr["is_fraud"].values) - 0.5) / n_train, alpha) - z_apex
    std_tpxgb_tr = float(np.std(d_tpxgb_tr) + 1e-7)
    tpxgb_norm_tr = d_tpxgb_tr / std_tpxgb_tr
    std_d57 = float(np.std(d46_norm_tr * tpxgb_norm_tr) + 1e-7)

    # Load Test Data
    print("\nLoading Test data and component predictions...", flush=True)
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    n_test = len(sample_sub)

    sub_hybrid = pd.read_csv(SUB_DIR / "frontier_grand_apex_hybrid_submission.csv")
    r_test_apex = (rankdata(sub_hybrid["is_fraud"].values) - 0.5) / n_test
    z_test_apex = rl_asym_fixed(r_test_apex, alpha)

    test_tabm = np.load(TABM_DIR / "test_tabm.npy")
    test_dual = np.load(DUAL_DIR / "test_dual_neural_bag3.npy")
    d1_test = rl_asym_fixed((rankdata(test_tabm)-0.5)/n_test, alpha) - rl_asym_fixed((rankdata(test_dual)-0.5)/n_test, alpha)

    test_res = np.load(DUAL_DIR / "test_resnet_bag3.npy")
    test_ft = np.load(DUAL_DIR / "test_ft_transformer_bag3.npy")
    d2_test = rl_asym_fixed((rankdata(test_res)-0.5)/n_test, alpha) - rl_asym_fixed((rankdata(test_ft)-0.5)/n_test, alpha)

    test_gb = np.load(BANK_DIR / "test_gb_bag10.npy")
    test_ohk = np.load(BANK_DIR / "test_gb_ohk.npy")
    d3_test = rl_asym_fixed((rankdata(test_gb)-0.5)/n_test, alpha) - rl_asym_fixed((rankdata(test_ohk)-0.5)/n_test, alpha)

    test_l3 = np.load(BANK_DIR / "test_lgb_diglead_l3.npy")
    test_l4 = np.load(BANK_DIR / "test_lgb_diglead_l4.npy")
    d4_test = rl_asym_fixed((rankdata(test_l3)-0.5)/n_test, alpha) - rl_asym_fixed((rankdata(test_l4)-0.5)/n_test, alpha)

    test_realmlp_bpe = np.load(WENI_DIR / "test_weni_realmlp_bpe_v2.npy")
    d5_test = rl_asym_fixed((rankdata(test_realmlp_bpe)-0.5)/n_test, alpha) - z_test_apex

    test_stealth = np.load(EXP9_DIR / "test_stealth_specialist.npy")
    d6_test = rl_asym_fixed((rankdata(test_stealth)-0.5)/n_test, alpha) - z_test_apex

    test_pseudo = np.load(EXP12_DIR / "test_pseudo_lgb.npy")
    d7_test = rl_asym_fixed((rankdata(test_pseudo)-0.5)/n_test, alpha) - z_test_apex

    test_v3 = np.load(REALMLP_DIR / "test_realmlp_v3.npy")
    d8_test = rl_asym_fixed((rankdata(test_v3)-0.5)/n_test, alpha) - z_test_apex

    test_exp14_delta = np.load(EXP14_DIR / "test_exp14_specialist_delta.npy")
    exp14_med = float(np.median(np.load(EXP14_DIR / "oof_exp14_specialist_delta.npy")))
    d9_test = test_exp14_delta - exp14_med

    test_cb = np.load(CATBOOST_DIR / "test_catboost_gpu_v2.npy")
    d10_test = rl_asym_fixed((rankdata(test_cb)-0.5)/n_test, alpha) - z_test_apex

    sub_yk = pd.read_csv(YK_DIR / "submission.csv")
    d11_test = rl_asym_fixed((rankdata(sub_yk["is_fraud"].values)-0.5)/n_test, alpha) - z_test_apex

    test_exp7 = np.load(EXP7_DIR / "test_exp7_neural.npy")
    d12_test = rl_asym_fixed((rankdata(test_exp7)-0.5)/n_test, alpha) - z_test_apex

    test_gbe = np.load(BANK_DIR / "test_gbe_bag3.npy")
    test_gbx = np.load(BANK_DIR / "test_gbx_bag5.npy")
    d13_test = rl_asym_fixed((rankdata(test_gbe)-0.5)/n_test, alpha) - rl_asym_fixed((rankdata(test_gbx)-0.5)/n_test, alpha)

    b_test = pd.read_csv(BIZZI_DIR / "test.csv")
    r_test_bizzi_lgb4 = (rankdata(b_test["lgb4"].values)-0.5)/n_test
    r_test_bizzi_xgb2 = (rankdata(b_test["xgb2"].values)-0.5)/n_test
    r_test_bizzi_glm = (rankdata(b_test["glmboost"].values)-0.5)/n_test
    d14_test = rl_asym_fixed(r_test_bizzi_lgb4, alpha) - z_test_apex
    d15_test = rl_asym_fixed(r_test_bizzi_xgb2, alpha) - z_test_apex

    test_tabm_pwl = np.load(TABM_V3_DIR / "test_tabm_pwl_v3.npy")
    r_test_tabm_pwl = (rankdata(test_tabm_pwl)-0.5)/n_test
    d16_test = rl_asym_fixed(r_test_tabm_pwl, alpha) - z_test_apex

    d17_test = rl_asym_fixed(r_test_bizzi_glm, alpha) - rl_asym_fixed(r_test_bizzi_xgb2, alpha)
    d18_test = rl_asym_fixed(r_test_tabm_pwl, alpha) - rl_asym_fixed(r_test_bizzi_lgb4, alpha)

    test_lgb_l2 = np.load(BANK_DIR / "test_lgb_diglead_l2.npy")
    r_test_lgb_l2 = (rankdata(test_lgb_l2)-0.5)/n_test
    d19_test = rl_asym_fixed(r_test_lgb_l2, alpha) - rl_asym_fixed((rankdata(test_l4)-0.5)/n_test, alpha)

    test_weni_tabm_bpe = np.load(WENI_DIR / "test_weni_tabm_bpe.npy")
    r_test_weni_tabm = (rankdata(test_weni_tabm_bpe)-0.5)/n_test
    d20_test = rl_asym_fixed(r_test_weni_tabm, alpha) - rl_asym_fixed(r_test_tabm_pwl, alpha)

    test_ebm_dig = np.load(BANK_DIR / "test_ebm_dig_bag.npy")
    r_test_ebm_dig = (rankdata(test_ebm_dig)-0.5)/n_test
    d21_test = rl_asym_fixed(r_test_ebm_dig, alpha) - z_test_apex

    test_realmlp_dig = np.load(BANK_DIR / "test_realmlp_dig.npy")
    r_test_realmlp_dig = (rankdata(test_realmlp_dig)-0.5)/n_test
    d22_test = rl_asym_fixed(r_test_realmlp_dig, alpha) - z_test_apex

    d23_test = (d17_test * d18_test) / std_d23
    d24_test = (d18_test * d19_test) / std_d24

    test_realmlp_rawdig = np.load(BANK_DIR / "test_realmlp_rawdig.npy")
    r_test_rawdig = (rankdata(test_realmlp_rawdig)-0.5)/n_test
    d25_test = rl_asym_fixed(r_test_rawdig, alpha) - z_test_apex

    tp_test = pd.read_csv(TABPFN_DIR / "pair_test_v4_lgb_tuned.csv")
    r_test_tp = (rankdata(tp_test["is_fraud"].values)-0.5)/n_test
    d26_test = rl_asym_fixed(r_test_tp, alpha) - z_test_apex

    d27_test = (d1_test * d26_test) / std_d27
    d28_test = (d2_test * d25_test) / std_d28

    test_my_cnt = np.load(MEGAYAK_DIG_DIR / "test_glm_cnt.npy")
    r_test_my_cnt = (rankdata(test_my_cnt)-0.5)/n_test
    d29_test = rl_asym_fixed(r_test_my_cnt, alpha) - z_test_apex

    d30_test = (d20_test * d21_test) / std_d30
    d31_test = (d3_test * d26_test) / std_d31
    d32_test = (d5_test * d21_test) / std_d32
    d33_test = (d26_test * d2_test) / std_d33
    d34_test = (np.tanh(d1_test) * d26_test) / std_d34
    d35_test = (np.maximum(0, d27_test) - np.maximum(0, -d28_test)) / std_d35

    test_cart_p = np.load(CARTOONIST_DIR / "preds.npy")
    r_cart_te = (rankdata(test_cart_p) - 0.5) / n_test
    d36_test = (rl_asym_fixed(r_cart_te, alpha) - z_test_apex) / std_d36

    with np.load(MONYA_DIR / "monya1_34m_lm_stack.npz") as b:
        monya_test_p = b["test_prob"]
    r_monya_te = (rankdata(monya_test_p) - 0.5) / n_test
    d37_test_raw = rl_asym_fixed(r_monya_te, alpha) - z_test_apex
    d37_test = d37_test_raw / std_d37

    d38_test = (d37_test_raw * d1_test) / std_d38

    dk_test_df = pd.read_csv(PINNED_DIR / "davutkursun_xgb_glm_bag_test.csv").sort_values("id")
    r_dk_te = (rankdata(dk_test_df["pred"].values) - 0.5) / n_test
    d_dk_te_raw = rl_asym_fixed(r_dk_te, alpha) - z_test_apex
    d39_test = (d_dk_te_raw * d26_test) / std_d39
    d40_test = d_dk_te_raw / std_d40

    # Calibrated meta_test for d41 & d42
    print("Computing verified calibrated meta_test for d41 & d42...", flush=True)
    published_oof = (xgb_oof, lm_oof)
    published_test = (test_cart_p, monya_test_p.astype(np.float64))
    meta_test = np.zeros(n_test)
    for k_fold, (fit, held) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(train, y)):
        curves = [IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(a[fit], y[fit])
                  for a in published_oof]
        cal_fit = [g.predict(a[fit]) + 1e-4 * a[fit] for g, a in zip(curves, published_oof)]
        cal_test = [g.predict(a) + 1e-4 * a for g, a in zip(curves, published_test)]
        alpha_fold = max([.35, .50, .65, .80],
                         key=lambda wt: roc_auc_score(y[fit], (1 - wt) * cal_fit[0] + wt * cal_fit[1]))
        meta_test += ((1 - alpha_fold) * cal_test[0] + alpha_fold * cal_test[1]) / 5

    r_cal_te = (rankdata(meta_test) - 0.5) / n_test
    d_cal_te_raw = rl_asym_fixed(r_cal_te, alpha) - z_test_apex
    d41_test = d_cal_te_raw / std_d41
    d42_test = (d_cal_te_raw * d26_test) / std_d42

    print("Computing deterministic test geometric support distance for d43, d45, d52, d53...", flush=True)
    test_dist = support_distance(train, test)
    d_tanh_dist_te = np.tanh(test_dist / 5.0)
    d_tanh_dist_norm_te = (d_tanh_dist_te - np.mean(support_dist_tr)) / (np.std(support_dist_tr) + 1e-7)

    d43_test = (d_tanh_dist_norm_te * d37_test) / std_d43
    d44_test = (d37_test_raw * d26_test) / std_d44
    d45_test = d_tanh_dist_norm_te

    # V24 Dimensions (d46..d49)
    test_lm7 = np.load(EXT_DIR / "lm7_test_5fold.npy")
    r_lm7_te = (rankdata(test_lm7) - 0.5) / n_test
    d_lm7_te_raw = rl_asym_fixed(r_lm7_te, alpha) - z_test_apex
    d46_test = d_lm7_te_raw / std_d46

    d47_test = (d_tanh_dist_norm_te * d46_test) / std_d47

    test_rmlp_allcat = np.load(BANK_DIR / "test_realmlp_allcat.npy")
    r_rmlp_te = (rankdata(test_rmlp_allcat) - 0.5) / n_test
    d_rmlp_te_raw = rl_asym_fixed(r_rmlp_te, alpha) - z_test_apex
    d48_test = (d_rmlp_te_raw * d1_test) / std_d48

    d49_test = (d46_test * d26_test) / std_d49

    # V25 Dimensions (d50..d57)
    print("Computing V25 test basis vectors (d50..d57)...", flush=True)
    # d50: Interaction LM-7 x Weni BPE CatBoost Depth-3
    test_bpe_cat3 = np.load(WENI_DIR / "test_weni_bpe_cat_d3.npy")
    r_bpe_cat3_te = (rankdata(test_bpe_cat3) - 0.5) / n_test
    d_bpe_cat3_te_raw = rl_asym_fixed(r_bpe_cat3_te, alpha) - z_test_apex
    bpe_cat3_norm_te = d_bpe_cat3_te_raw / std_bpe_cat3_tr
    d50_test = (d46_test * bpe_cat3_norm_te) / std_d50

    # d51: Interaction Wide LM Stack x First-Party TabM
    test_wide_lm = np.load(ART_DIR / "wide_lm_stack_test.npy")
    r_wide_lm_te = (rankdata(test_wide_lm) - 0.5) / n_test
    d_wide_lm_te_raw = rl_asym_fixed(r_wide_lm_te, alpha) - z_test_apex
    wide_lm_norm_te = d_wide_lm_te_raw / std_wide_lm_tr
    d51_test = (wide_lm_norm_te * d1_test) / std_d51

    # d52: Upper-Tail Specialist Gate (r > 0.70) x Support Distance
    gate_upper_te = 1.0 / (1.0 + np.exp(-30.0 * (r_test_apex - 0.70)))
    d52_test = (gate_upper_te * d_tanh_dist_norm_te) / std_d52

    # d53: Interaction Wide LM Stack x Support Distance
    d53_test = (wide_lm_norm_te * d_tanh_dist_norm_te) / std_d53

    # d54: Wide LM Stack Direct Margin vs Apex
    d54_test = wide_lm_norm_te

    # d55: Weni BPE LightGBM Leaves-4 vs Apex
    test_bpe_lgb4 = np.load(WENI_DIR / "test_weni_bpe_lgb_l4.npy")
    r_bpe_lgb4_te = (rankdata(test_bpe_lgb4) - 0.5) / n_test
    d_bpe_lgb4_te_raw = rl_asym_fixed(r_bpe_lgb4_te, alpha) - z_test_apex
    d55_test = d_bpe_lgb4_te_raw / std_d55

    # d56: TabPFN V4 CatBoost Tuned vs Apex
    df_tpcat_te = pd.read_csv(TABPFN_DIR / "pair_test_v4_cat_tuned.csv")
    r_tpcat_te = (rankdata(df_tpcat_te["is_fraud"].values) - 0.5) / n_test
    d_tpcat_te_raw = rl_asym_fixed(r_tpcat_te, alpha) - z_test_apex
    d56_test = d_tpcat_te_raw / std_d56

    # d57: Interaction LM-7 x TabPFN V4 XGB Tuned
    df_tpxgb_te = pd.read_csv(TABPFN_DIR / "pair_test_v4_xgb_tuned.csv")
    r_tpxgb_te = (rankdata(df_tpxgb_te["is_fraud"].values) - 0.5) / n_test
    d_tpxgb_te_raw = rl_asym_fixed(r_tpxgb_te, alpha) - z_test_apex
    tpxgb_norm_te = d_tpxgb_te_raw / std_tpxgb_tr
    d57_test = (d46_test * tpxgb_norm_te) / std_d57

    d_test_all = [
        d1_test, d2_test, d3_test, d4_test, d5_test, d6_test, d7_test, d8_test,
        d9_test, d10_test, d11_test, d12_test, d13_test, d14_test, d15_test, d16_test,
        d17_test, d18_test, d19_test, d20_test, d21_test, d22_test, d23_test, d24_test,
        d25_test, d26_test, d27_test, d28_test, d29_test, d30_test,
        d31_test, d32_test, d33_test, d34_test, d35_test,
        d36_test, d37_test, d38_test, d39_test, d40_test,
        d41_test, d42_test, d43_test, d44_test, d45_test,
        d46_test, d47_test, d48_test, d49_test,
        d50_test, d51_test, d52_test, d53_test, d54_test, d55_test, d56_test, d57_test
    ]
    assert len(d_test_all) == 57, f"Expected 57 dimensions, got {len(d_test_all)}"

    print("Computing cumulative test perturbation...", flush=True)
    delta_total_test = sum(w[i] * d_test_all[i] for i in range(57))

    gate_test = 1.0 / (1.0 + np.exp(-k * (r_test_apex - r0)))
    z_shield_test = z_test_apex + gate_test * delta_total_test
    r_shield_test = (rankdata(z_shield_test) - 0.5) / n_test

    # Compute Gold-Standard ZALL_21 Manifold on Test Set
    print("\nComputing Gold-Standard ZALL_21+Z3 Zero-Fraud Manifold across Train & Test...")
    zall_tr = np.load(EXP_DIR / "zall_21_train_mask.npy")
    clean_te = get_clean(test)
    zall21_te = compute_zall_21_z3(test, clean_te)
    print(f"  ZALL_21+Z3 Train Coverage: {zall_tr.sum():,} ({zall_tr.mean():.2%}) | Frauds: {y[zall_tr].sum()}")
    print(f"  ZALL_21+Z3 Test Coverage : {zall21_te.sum():,} ({zall21_te.mean():.2%})")

    cv_tag = f"cv{int(round(pooled_auc * 1e6))}"

    # 1. Output Sovereign Summit Peak CV Shield V25 (Gold ZALL_21)
    sub_shield_v25_zall21 = apply_rank_preserving_manifold(r_shield_test, zall21_te)
    assert len(sub_shield_v25_zall21) == len(sample_sub)
    assert not np.isnan(sub_shield_v25_zall21).any()
    assert (sub_shield_v25_zall21 >= 0).all() and (sub_shield_v25_zall21 <= 1).all()

    sub_shield_z25_path = SUB_DIR / f"sovereign_{cv_tag}_shield_v25_zall21_submission.csv"
    pd.DataFrame({"id": sample_sub["id"].values, "is_fraud": sub_shield_v25_zall21}).to_csv(sub_shield_z25_path, index=False)
    print(f"✅ [1/3] Generated Shield V25 (ZALL_21) Submission: {sub_shield_z25_path.name} ({sub_shield_z25_path.stat().st_size / (1024*1024):.2f} MB)")

    # 2. Output Sovereign Dual-Shield SOTA Apex V25 (95% Areeb Ali 0.95799 Anchor + 5% Shield V25 Hedge under ZALL_21)
    print("\nGenerating Sovereign Dual-Shield SOTA Apex V25 (0.95799 Benchmark + 5% Shield V25 Hedge)...")
    sub_sota_095799 = pd.read_csv(AREEB99_DIR / "submission_095799.csv")["is_fraud"].values
    w_shield = 0.05
    z_sota99 = rl_asym_fixed(sub_sota_095799, alpha)
    z_shield25_z21 = rl_asym_fixed(sub_shield_v25_zall21, alpha)
    z_dual_sota25 = (1.0 - w_shield) * z_sota99 + w_shield * z_shield25_z21
    dual_sota25_calib = apply_rank_preserving_manifold(z_dual_sota25, zall21_te)

    sub_dual_sota25_path = SUB_DIR / "sovereign_dual_shield_sota_apex_v25_zall21_submission.csv"
    pd.DataFrame({"id": sample_sub["id"].values, "is_fraud": dual_sota25_calib}).to_csv(sub_dual_sota25_path, index=False)
    print(f"✅ [2/3] Generated Dual-Shield SOTA Apex V25 Submission: {sub_dual_sota25_path.name}")

    # 3. Output Sovereign Tri-Summit Apex V25 (50% Areeb99 + 45% Dennis V82 + 5% Shield V25 Hedge under ZALL_21)
    print("\nGenerating Sovereign Tri-Summit Apex V25 (50% Areeb99 + 45% Dennis V82 + 5% Shield V25 Hedge)...")
    sub_dennis_v82 = pd.read_csv(DENNIS_DIR / "submission_dennis_v82.csv")["is_fraud"].values
    z_dennis82 = rl_asym_fixed(sub_dennis_v82, alpha)
    z_tri_sota25 = 0.50 * z_sota99 + 0.45 * z_dennis82 + 0.05 * z_shield25_z21
    tri_sota25_calib = apply_rank_preserving_manifold(z_tri_sota25, zall21_te)

    sub_tri_sota25_path = SUB_DIR / "sovereign_tri_summit_apex_v25_zall21_submission.csv"
    pd.DataFrame({"id": sample_sub["id"].values, "is_fraud": tri_sota25_calib}).to_csv(sub_tri_sota25_path, index=False)
    print(f"✅ [3/3] Generated Tri-Summit Apex V25 Submission: {sub_tri_sota25_path.name}")

    # Diagnostics and Correlations
    print("\n--- Diagnostic & Rank Correlation Matrix ---")
    sub_shield_v24 = pd.read_csv(SUB_DIR / "sovereign_cv953424_shield_v24_zall21_submission.csv")["is_fraud"].values
    sub_apex_v24 = pd.read_csv(SUB_DIR / "sovereign_dual_shield_sota_apex_v24_zall21_submission.csv")["is_fraud"].values

    print(f"  Shield V25 vs Shield V24 Spearman:     {spearmanr(sub_shield_v25_zall21, sub_shield_v24)[0]:.7f}")
    print(f"  Apex V25 (Dual) vs Apex V24 Spearman:   {spearmanr(dual_sota25_calib, sub_apex_v24)[0]:.7f}")
    print(f"  Apex V25 (Tri)  vs Apex V24 Spearman:   {spearmanr(tri_sota25_calib, sub_apex_v24)[0]:.7f}")
    print(f"  Apex V25 (Tri)  vs Dennis V82 Spearman: {spearmanr(tri_sota25_calib, sub_dennis_v82)[0]:.7f}")
    print(f"  Modified ranks in Dual SOTA V25:        {int(np.sum(rankdata(dual_sota25_calib) != rankdata(sub_sota_095799))):,}")

    print(f"\nAll submissions generated successfully in {time.time()-t0:.1f}s.")
    print("=" * 80)


if __name__ == "__main__":
    main()
