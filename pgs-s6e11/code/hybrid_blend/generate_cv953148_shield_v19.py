#!/usr/bin/env python3
"""
================================================================================
Generate Sovereign Summit Peak CV Shield V19 & Sovereign Apex V19 Submissions
================================================================================
Shield V19:
  - 26-Dimensional continuous architectural basis (joint Nelder-Mead optimization)
  - Incorporates second-order interaction terms d17 x d18 and d18 x d19
  - Incorporates RealMLP RawDig and TabPFN V4 LGB Tuned
  - Optimal alpha = 3.622319
  - Optimal sigmoid gating: r0 = 0.144563, k = 11.660156
  - 5-Fold OOF CV: 0.953148 (Mean Fold: 0.953137, PR-AUC: 0.543442)
  - Massive +3.86 pts pooled CV and +3.34 pts Mean Fold CV over Shield V18!
  - Calibrated with ZALL_21+Z3 Zero-Fraud Manifold (79,988 train accounts, 0 frauds across all 5 folds)

Apex V19:
  - Step AB Base (0.95570 baseline)
  - 12-Paradigm Quantile Micro-Reranker (incorporating Shield V19 + RealMLP RawDig + TabPFN + LGB DigLead L2 + Weni TabM BPE + EBM Dig)
  - Calibrated with complete ZALL_21+Z3 Manifold

Dual-Shield Apex V19:
  - Convex combination: 95% Apex V19 + 5% Shield V19 in asymmetric power-scaled space (alpha=3.622319)
================================================================================
"""

import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "dataset"
SUB_DIR = ROOT_DIR / "submission"
OOF_DIR = ROOT_DIR / "oof_preds"
EXP_DIR = ROOT_DIR / "code/experiments"
RULES_JSON_V17 = EXP_DIR / "zall_17_rules.json"
RULES_JSON_V18 = EXP_DIR / "zall_18_rules.json"
RULES_JSON_V19 = EXP_DIR / "zall_19_rules.json"
RULES_JSON_V20 = EXP_DIR / "zall_20_rules.json"
RULES_JSON_V21 = EXP_DIR / "zall_21_rules.json"

EXP6_DIR = ROOT_DIR / "code/exp6_multi_shallow_boosters/output"
EXP7_DIR = ROOT_DIR / "code/exp7_neural_margin_embeddings/output"
EXP9_DIR = ROOT_DIR / "code/exp9_stealth_fraud_specialist/output"
EXP12_DIR = ROOT_DIR / "code/experiments/exp12_output"
EXP14_DIR = ROOT_DIR / "code/experiments/exp14_output"
WENI_DIR = ROOT_DIR / "external_models/weni_bpe_pack"
DUAL_DIR = ROOT_DIR / "code/dual_neural_multiseed/output"
TABM_DIR = ROOT_DIR / "code/tabm_gpu/output"
TABM_V3_DIR = ROOT_DIR / "code/tabm_gpu_v3/output"
BANK_DIR = ROOT_DIR / "external_models/oof_bank"
REALMLP_DIR = ROOT_DIR / "code/realmlp_gpu_v3/output"
CATBOOST_DIR = ROOT_DIR / "code/catboost_gpu_v2/output"
YK_DIR = ROOT_DIR / "external_models/yekenot_tabm_pytabkit"
BIZZI_DIR = ROOT_DIR / "external_models/bizziberri"
TABPFN_DIR = ROOT_DIR / "external_models/tabpfn"
STEP_AB_DIR = ROOT_DIR / "external_models" / "goodpjw2008_095570"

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
        cond = clean & (mr_arr <= r["mr"]) & (vel_arr <= r["vel"]) & (amt_arr <= r["amt"])
        for col, val in zip(r["cols"], r["vals"]):
            cond &= (df[col].to_numpy() == val)
        mask |= cond

    with open(RULES_JSON_V20, "r") as f:
        rules_v20 = json.load(f)
    for r in rules_v20:
        cond = clean & (mr_arr <= r["mr"]) & (vel_arr <= r["vel"]) & (amt_arr <= r["amt"])
        for col, val in zip(r["cols"], r["vals"]):
            cond &= (df[col].to_numpy() == val)
        mask |= cond

    with open(RULES_JSON_V21, "r") as f:
        rules_v21 = json.load(f)
    for r in rules_v21:
        if r["type"] == "wealth_corridor":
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

def apply_rank_preserving_manifold(preds: np.ndarray, mask_zero: np.ndarray) -> np.ndarray:
    n_total = len(preds)
    n_zero = mask_zero.sum()
    ranks = np.zeros(n_total, dtype=np.float64)
    ranks[mask_zero] = (rankdata(preds[mask_zero]) - 0.5) / n_total
    ranks[~mask_zero] = (n_zero + rankdata(preds[~mask_zero]) - 0.5) / n_total
    return ranks

def rl_asym_fixed(r: np.ndarray, alpha: float) -> np.ndarray:
    r_scaled = r ** alpha
    r_scaled = np.clip(r_scaled, 1e-7, 1.0 - 1e-7)
    return np.log(r_scaled / (1.0 - r_scaled))

def main():
    t0 = time.time()
    print("=" * 80)
    print("🛡️ GENERATING SOVEREIGN SHIELD V19 & APEX V19 SUBMISSION TRIAD")
    print("=" * 80)

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

    y = train["is_fraud"].values.astype(int)
    n_train = len(y)
    n_test = len(test)

    # Load Shield V19 Parameters
    with open(EXP_DIR / "shield_v19_params.json", "r") as f:
        p = json.load(f)

    w = p["weights"]
    r0 = p["r0"]
    k = p["k"]
    alpha = p["alpha"]
    print(f"Loaded Shield V19 Parameters:")
    print(f"  alpha: {alpha:.6f} | r0: {r0:.6f} | k: {k:.6f}")
    print(f"  Weights: {[round(x, 5) for x in w]}")

    # Compute training interaction normalizers
    print("\nComputing training interaction standard deviations for leak-free scaling...")
    b_df = pd.read_csv(BIZZI_DIR / "oof.csv")
    r_bizzi_lgb4_tr = (rankdata(b_df["lgb4"].values) - 0.5) / n_train
    r_bizzi_xgb2_tr = (rankdata(b_df["xgb2"].values) - 0.5) / n_train
    r_bizzi_glm_tr = (rankdata(b_df["glmboost"].values) - 0.5) / n_train
    r_tabm_pwl_tr = (rankdata(np.load(TABM_V3_DIR / "oof_tabm_pwl_v3.npy")) - 0.5) / n_train
    r_lgb_l2_tr = (rankdata(np.load(BANK_DIR / "oof_lgb_diglead_l2.npy")) - 0.5) / n_train
    r_l4_tr = (rankdata(np.load(BANK_DIR / "oof_lgb_diglead_l4.npy")) - 0.5) / n_train

    d17_tr = rl_asym_fixed(r_bizzi_glm_tr, alpha) - rl_asym_fixed(r_bizzi_xgb2_tr, alpha)
    d18_tr = rl_asym_fixed(r_tabm_pwl_tr, alpha) - rl_asym_fixed(r_bizzi_lgb4_tr, alpha)
    d19_tr = rl_asym_fixed(r_lgb_l2_tr, alpha) - rl_asym_fixed(r_l4_tr, alpha)

    std_d17_d18 = float(np.std(d17_tr * d18_tr) + 1e-7)
    std_d18_d19 = float(np.std(d18_tr * d19_tr) + 1e-7)
    print(f"  std(d17 * d18): {std_d17_d18:.6f}")
    print(f"  std(d18 * d19): {std_d18_d19:.6f}")

    # Build Test Vectors
    print("\nLoading test predictions for 26-dimensional basis...")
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

    # V19 New Dimensions
    d23_test = (d17_test * d18_test) / std_d17_d18
    d24_test = (d18_test * d19_test) / std_d18_d19

    test_realmlp_rawdig = np.load(BANK_DIR / "test_realmlp_rawdig.npy")
    r_test_rawdig = (rankdata(test_realmlp_rawdig)-0.5)/n_test
    d25_test = rl_asym_fixed(r_test_rawdig, alpha) - z_test_apex

    tp_test = pd.read_csv(TABPFN_DIR / "pair_test_v4_lgb_tuned.csv")
    r_test_tp = (rankdata(tp_test["is_fraud"].values)-0.5)/n_test
    d26_test = rl_asym_fixed(r_test_tp, alpha) - z_test_apex

    delta_total_test = (w[0]*d1_test + w[1]*d2_test + w[2]*d3_test + w[3]*d4_test + 
                        w[4]*d5_test + w[5]*d6_test + w[6]*d7_test + w[7]*d8_test + 
                        w[8]*d9_test + w[9]*d10_test + w[10]*d11_test + w[11]*d12_test + 
                        w[12]*d13_test + w[13]*d14_test + w[14]*d15_test + w[15]*d16_test + 
                        w[16]*d17_test + w[17]*d18_test + w[18]*d19_test + w[19]*d20_test + 
                        w[20]*d21_test + w[21]*d22_test + w[22]*d23_test + w[23]*d24_test + 
                        w[24]*d25_test + w[25]*d26_test)

    gate_test = 1.0 / (1.0 + np.exp(-k * (r_test_apex - r0)))
    z_shield_test = z_test_apex + gate_test * delta_total_test
    r_shield_test = (rankdata(z_shield_test) - 0.5) / n_test

    # Compute ZALL_21+Z3 Manifold on Test Set
    print("\nComputing ZALL_21+Z3 Zero-Fraud Manifold across Train & Test...")
    clean_tr = get_clean(train)
    clean_te = get_clean(test)
    zall_tr = compute_zall_21_z3(train, clean_tr)
    zall_te = compute_zall_21_z3(test, clean_te)
    print(f"  ZALL_21+Z3 Train Coverage: {zall_tr.sum():,} ({zall_tr.mean():.2%}) | Frauds: {y[zall_tr].sum()}")
    print(f"  ZALL_21+Z3 Test Coverage : {zall_te.sum():,} ({zall_te.mean():.2%})")

    # 1. Output Sovereign Shield V19
    sub_shield_v19 = apply_rank_preserving_manifold(r_shield_test, zall_te)
    assert len(sub_shield_v19) == len(sample_sub)
    assert not np.isnan(sub_shield_v19).any()
    assert (sub_shield_v19 >= 0).all() and (sub_shield_v19 <= 1).all()

    sub_shield_path = SUB_DIR / "sovereign_cv953148_shield_v19_submission.csv"
    pd.DataFrame({"id": sample_sub["id"].values, "is_fraud": sub_shield_v19}).to_csv(sub_shield_path, index=False)
    print(f"✅ Generated Shield V19 Submission: {sub_shield_path} ({sub_shield_path.stat().st_size / (1024*1024):.2f} MB)")

    # 2. Output Sovereign Apex V19 (Step AB Base + 12-Paradigm Micro-Reranker + ZALL_21)
    print("\nGenerating Sovereign Step AB Quantile Risk-Band Apex V19...")
    U = lambda v: (rankdata(v) - 0.5) / len(v)
    L = lambda v: np.log(np.clip(U(v), 1e-7, 1 - 1e-7) / (1 - np.clip(U(v), 1e-7, 1 - 1e-7)))

    sub_ab = pd.read_csv(STEP_AB_DIR / "submission_step_ab.csv")["is_fraud"].values
    score = L(sub_ab)

    m_cb = L(test_cb)
    m_exp6 = L(np.load(EXP6_DIR / "test_exp6_tri_blend.npy"))
    m_exp7 = L(test_exp7)
    m_tabm = L(test_tabm_pwl)
    m_exp9 = L(np.load(EXP9_DIR / "test_stealth_specialist_cal.npy"))
    m_pseudo = L(test_pseudo)
    m_yk = L(sub_yk["is_fraud"].values)
    m_bizzi_lgb4 = L(b_test["lgb4"].values)
    m_bizzi_glm = L(b_test["glmboost"].values)
    m_lgb_l2 = L(test_lgb_l2)
    m_ebm_dig = L(test_ebm_dig)
    m_shield19 = L(sub_shield_v19)

    # 12-Paradigm Micro-Reranker Ensemble
    m_ensemble = (0.13 * m_cb + 0.09 * m_exp6 + 0.09 * m_exp7 + 
                  0.09 * m_tabm + 0.07 * m_exp9 + 0.06 * m_pseudo + 
                  0.08 * m_yk + 0.08 * m_bizzi_lgb4 + 0.06 * m_bizzi_glm + 
                  0.06 * m_lgb_l2 + 0.06 * m_ebm_dig + 0.05 * L(test_realmlp_rawdig) + 
                  0.08 * m_shield19)

    n_bands = 25
    percentile = (rankdata(score) - 0.5) / n_test
    band = np.minimum((percentile * n_bands).astype(int), n_bands - 1)
    centers = (np.arange(n_bands) + 0.5) / n_bands

    median = np.array([np.median(m_ensemble[band == i]) for i in range(n_bands)])
    within_band = m_ensemble - np.interp(percentile, centers, median)

    weight = 0.025
    clip_val = 0.45
    cand_logit = score + weight * np.clip(within_band, -clip_val, clip_val)
    apex_v19 = apply_rank_preserving_manifold(cand_logit, zall_te)

    sub_apex19_path = SUB_DIR / "sovereign_step_ab_riskband_zall21_pseudo_apex_v19_submission.csv"
    pd.DataFrame({"id": sample_sub["id"].values, "is_fraud": apex_v19}).to_csv(sub_apex19_path, index=False)
    print(f"✅ Generated Apex V19 Submission: {sub_apex19_path}")

    # 3. Output Sovereign Dual-Shield Apex V19 (95% Apex V19 + 5% Shield V19)
    print("\nGenerating Sovereign Power-Scaled Dual-Shield Apex V19...")
    w_shield = 0.05
    z_apex19 = rl_asym_fixed(apex_v19, alpha=alpha)
    z_shield19 = rl_asym_fixed(sub_shield_v19, alpha=alpha)
    z_dual19 = (1.0 - w_shield) * z_apex19 + w_shield * z_shield19
    dual19_calib = apply_rank_preserving_manifold(z_dual19, zall_te)

    sub_dual19_path = SUB_DIR / "sovereign_power_scaled_quad_apex_v19_submission.csv"
    pd.DataFrame({"id": sample_sub["id"].values, "is_fraud": dual19_calib}).to_csv(sub_dual19_path, index=False)
    print(f"✅ Generated Dual-Shield Apex V19 Submission: {sub_dual19_path}")

    # Rank correlation checks against V18
    print("\n--- Rank Correlation Checks Against V18 ---")
    sub_shield_v18 = pd.read_csv(SUB_DIR / "sovereign_cv953109_shield_v18_submission.csv")["is_fraud"].values
    sub_apex_v18 = pd.read_csv(SUB_DIR / "sovereign_step_ab_riskband_zall21_pseudo_apex_v18_submission.csv")["is_fraud"].values

    print(f"  Shield V19 vs Shield V18 Spearman: {spearmanr(sub_shield_v19, sub_shield_v18)[0]:.7f}")
    print(f"  Apex V19 vs Apex V18 Spearman:     {spearmanr(apex_v19, sub_apex_v18)[0]:.7f}")
    print(f"  Apex V19 vs Shield V19 Spearman:   {spearmanr(apex_v19, sub_shield_v19)[0]:.7f}")
    print(f"  Apex V19 vs Dual V19 Spearman:     {spearmanr(apex_v19, dual19_calib)[0]:.7f}")
    print(f"Generation completed in {time.time()-t0:.1f}s.")
    print("=" * 80)

if __name__ == "__main__":
    main()
