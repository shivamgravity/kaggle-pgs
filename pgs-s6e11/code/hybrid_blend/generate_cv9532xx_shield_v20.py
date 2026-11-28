#!/usr/bin/env python3
"""
================================================================================
Generate Sovereign Summit Peak CV Shield V20 & Sovereign Apex V20 Submissions
================================================================================
Shield V20:
  - 30-Dimensional continuous architectural basis (joint Nelder-Mead optimization)
  - Incorporates:
      * d23: Interaction d17 x d18 (Bizzi GLMBoost/XGB2 x TabM PWL/Bizzi LGB4)
      * d24: Interaction d18 x d19 (TabM PWL/Bizzi LGB4 x LGB DigLead L2/L4)
      * d25: RealMLP RawDig vs Apex
      * d26: TabPFN V4 LGB Tuned vs Apex
      * d27: Interaction d1 x d26 (First-Party TabM x TabPFN V4 LGB)
      * d28: Interaction d2 x d25 (ResNet Entity Embeddings x RealMLP RawDig)
      * d29: MegaYak GLM Cnt vs Apex
      * d30: Interaction d20 x d21 (Weni TabM BPE x EBM Dig GAM)
  - Continuous joint gate optimization (r0, k) & asymmetric power scale alpha
  - Calibrated with ZALL_22+Z3 Zero-Fraud Manifold (84,221 train accounts, 0 frauds across all 5 folds)

Apex V20:
  - Step AB Base (0.95570 baseline)
  - 13-Paradigm Quantile Micro-Reranker (incorporating Shield V20 + RealMLP RawDig + TabPFN + LGB DigLead L2 + Weni TabM BPE + EBM Dig)
  - Calibrated with complete ZALL_22+Z3 Manifold

Dual-Shield Apex V20:
  - Convex combination: 95% Apex V20 + 5% Shield V20 in asymmetric power-scaled space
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
RULES_JSON_V22 = EXP_DIR / "zall_22_rules.json"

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
MEGAYAK_DIG_DIR = ROOT_DIR / "external_models/megayak_digit"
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

def compute_zall_22_z3(df, clean):
    mask = compute_zall_21_z3(df, clean)
    mr_arr = df['merchant_risk_score'].to_numpy()
    vel_arr = df['velocity_score'].to_numpy()
    amt_arr = df['amount_usd'].to_numpy()
    hrs_arr = df['hours_since_last_txn'].to_numpy()
    txn_arr = df['txn_count_last_24h'].to_numpy()

    with open(RULES_JSON_V22, "r") as f:
        rules_v22 = json.load(f)

    for r in rules_v22:
        if r["type"] == "cadence_corridor":
            cond = (clean & 
                    (hrs_arr >= r["hrs"]) & 
                    (txn_arr <= r["txn_count"]) & 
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
    print("🛡️ GENERATING SOVEREIGN SHIELD V20 & APEX V20 SUBMISSION TRIAD")
    print("=" * 80)

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

    y = train["is_fraud"].values.astype(int)
    n_train = len(y)
    n_test = len(test)

    # Load Shield V20 Parameters
    param_path = EXP_DIR / "shield_v20_params.json"
    with open(param_path, "r") as f:
        p = json.load(f)

    w = p["weights"]
    r0 = p["r0"]
    k = p["k"]
    alpha = p["alpha"]
    pooled_auc = p["pooled_auc"]
    mean_fold_auc = p["mean_fold_auc"]
    print(f"Loaded Shield V20 Parameters (from {param_path.name}):")
    print(f"  Pooled CV AUC: {pooled_auc:.6f} | Mean Fold AUC: {mean_fold_auc:.6f}")
    print(f"  alpha: {alpha:.6f} | r0: {r0:.6f} | k: {k:.6f}")
    print(f"  Weights (30D): {[round(x, 5) for x in w]}")

    # Compute training interaction normalizers
    print("\nComputing training interaction standard deviations for leak-free scaling...")
    oof_apex = np.load(SUB_DIR / "oof_grand_apex_mega_ensemble.npy")
    r_apex_tr = (rankdata(oof_apex) - 0.5) / n_train
    z_apex_tr = rl_asym_fixed(r_apex_tr, alpha)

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

    # V20 interactions:
    oof_tabm_tr = np.load(TABM_DIR / "oof_tabm.npy")
    oof_dual_tr = np.load(DUAL_DIR / "oof_dual_neural_bag3.npy")
    d1_tr = rl_asym_fixed((rankdata(oof_tabm_tr)-0.5)/n_train, alpha) - rl_asym_fixed((rankdata(oof_dual_tr)-0.5)/n_train, alpha)

    tp_df = pd.read_csv(TABPFN_DIR / "pair_oof_v4_lgb_tuned.csv")
    d26_tr = rl_asym_fixed((rankdata(tp_df["is_fraud"].values)-0.5)/n_train, alpha) - z_apex_tr

    oof_res_tr = np.load(DUAL_DIR / "oof_resnet_bag3.npy")
    oof_ft_tr = np.load(DUAL_DIR / "oof_ft_transformer_bag3.npy")
    d2_tr = rl_asym_fixed((rankdata(oof_res_tr)-0.5)/n_train, alpha) - rl_asym_fixed((rankdata(oof_ft_tr)-0.5)/n_train, alpha)

    oof_rawdig_tr = np.load(BANK_DIR / "oof_realmlp_rawdig.npy")
    d25_tr = rl_asym_fixed((rankdata(oof_rawdig_tr)-0.5)/n_train, alpha) - z_apex_tr

    oof_weni_tabm_tr = np.load(WENI_DIR / "oof_weni_tabm_bpe.npy")
    d20_tr = rl_asym_fixed((rankdata(oof_weni_tabm_tr)-0.5)/n_train, alpha) - rl_asym_fixed(r_tabm_pwl_tr, alpha)

    oof_ebm_tr = np.load(BANK_DIR / "oof_ebm_dig_bag.npy")
    d21_tr = rl_asym_fixed((rankdata(oof_ebm_tr)-0.5)/n_train, alpha) - z_apex_tr

    std_d1_d26 = float(np.std(d1_tr * d26_tr) + 1e-7)
    std_d2_d25 = float(np.std(d2_tr * d25_tr) + 1e-7)
    std_d20_d21 = float(np.std(d20_tr * d21_tr) + 1e-7)

    print(f"  std(d17 * d18): {std_d17_d18:.6f}")
    print(f"  std(d18 * d19): {std_d18_d19:.6f}")
    print(f"  std(d1 * d26) : {std_d1_d26:.6f}")
    print(f"  std(d2 * d25) : {std_d2_d25:.6f}")
    print(f"  std(d20 * d21): {std_d20_d21:.6f}")

    # Build Test Vectors (30 Dimensions)
    print("\nLoading test predictions for 30-dimensional basis...")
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

    d23_test = (d17_test * d18_test) / std_d17_d18
    d24_test = (d18_test * d19_test) / std_d18_d19

    test_realmlp_rawdig = np.load(BANK_DIR / "test_realmlp_rawdig.npy")
    r_test_rawdig = (rankdata(test_realmlp_rawdig)-0.5)/n_test
    d25_test = rl_asym_fixed(r_test_rawdig, alpha) - z_test_apex

    tp_test = pd.read_csv(TABPFN_DIR / "pair_test_v4_lgb_tuned.csv")
    r_test_tp = (rankdata(tp_test["is_fraud"].values)-0.5)/n_test
    d26_test = rl_asym_fixed(r_test_tp, alpha) - z_test_apex

    # V20 Additions:
    d27_test = (d1_test * d26_test) / std_d1_d26
    d28_test = (d2_test * d25_test) / std_d2_d25

    test_my_cnt = np.load(MEGAYAK_DIG_DIR / "test_glm_cnt.npy")
    r_test_my_cnt = (rankdata(test_my_cnt)-0.5)/n_test
    d29_test = rl_asym_fixed(r_test_my_cnt, alpha) - z_test_apex

    d30_test = (d20_test * d21_test) / std_d20_d21

    d_test_all = [
        d1_test, d2_test, d3_test, d4_test, d5_test, d6_test, d7_test, d8_test,
        d9_test, d10_test, d11_test, d12_test, d13_test, d14_test, d15_test, d16_test,
        d17_test, d18_test, d19_test, d20_test, d21_test, d22_test, d23_test, d24_test,
        d25_test, d26_test, d27_test, d28_test, d29_test, d30_test
    ]
    assert len(d_test_all) == 30

    delta_total_test = sum(w[i] * d_test_all[i] for i in range(30))

    gate_test = 1.0 / (1.0 + np.exp(-k * (r_test_apex - r0)))
    z_shield_test = z_test_apex + gate_test * delta_total_test
    r_shield_test = (rankdata(z_shield_test) - 0.5) / n_test

    # Compute ZALL_22+Z3 Manifold on Test Set
    print("\nComputing ZALL_22+Z3 Zero-Fraud Manifold across Train & Test...")
    zall_tr = np.load(EXP_DIR / "zall_22_train_mask.npy")
    clean_te = get_clean(test)
    zall_te = compute_zall_22_z3(test, clean_te)
    print(f"  ZALL_22+Z3 Train Coverage: {zall_tr.sum():,} ({zall_tr.mean():.2%}) | Frauds: {y[zall_tr].sum()}")
    print(f"  ZALL_22+Z3 Test Coverage : {zall_te.sum():,} ({zall_te.mean():.2%})")

    # 1. Output Sovereign Shield V20
    sub_shield_v20 = apply_rank_preserving_manifold(r_shield_test, zall_te)
    assert len(sub_shield_v20) == len(sample_sub)
    assert not np.isnan(sub_shield_v20).any()
    assert (sub_shield_v20 >= 0).all() and (sub_shield_v20 <= 1).all()

    cv_tag = f"cv{int(round(pooled_auc * 1e6))}"
    sub_shield_path = SUB_DIR / f"sovereign_{cv_tag}_shield_v20_submission.csv"
    pd.DataFrame({"id": sample_sub["id"].values, "is_fraud": sub_shield_v20}).to_csv(sub_shield_path, index=False)
    print(f"✅ Generated Shield V20 Submission: {sub_shield_path} ({sub_shield_path.stat().st_size / (1024*1024):.2f} MB)")

    # 2. Output Sovereign Apex V20 (Step AB Base + 13-Paradigm Micro-Reranker + ZALL_22)
    print("\nGenerating Sovereign Step AB Quantile Risk-Band Apex V20...")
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
    m_shield20 = L(sub_shield_v20)

    # 13-Paradigm Micro-Reranker Ensemble (integrating Shield V20)
    m_ensemble = (0.13 * m_cb + 0.09 * m_exp6 + 0.09 * m_exp7 + 
                  0.09 * m_tabm + 0.07 * m_exp9 + 0.06 * m_pseudo + 
                  0.08 * m_yk + 0.08 * m_bizzi_lgb4 + 0.06 * m_bizzi_glm + 
                  0.06 * m_lgb_l2 + 0.06 * m_ebm_dig + 0.05 * L(test_realmlp_rawdig) + 
                  0.08 * m_shield20)

    n_bands = 25
    percentile = (rankdata(score) - 0.5) / n_test
    band = np.minimum((percentile * n_bands).astype(int), n_bands - 1)
    centers = (np.arange(n_bands) + 0.5) / n_bands

    median = np.array([np.median(m_ensemble[band == i]) for i in range(n_bands)])
    within_band = m_ensemble - np.interp(percentile, centers, median)

    weight = 0.025
    clip_val = 0.45
    cand_logit = score + weight * np.clip(within_band, -clip_val, clip_val)
    apex_v20 = apply_rank_preserving_manifold(cand_logit, zall_te)

    sub_apex20_path = SUB_DIR / "sovereign_step_ab_riskband_zall22_pseudo_apex_v20_submission.csv"
    pd.DataFrame({"id": sample_sub["id"].values, "is_fraud": apex_v20}).to_csv(sub_apex20_path, index=False)
    print(f"✅ Generated Apex V20 Submission: {sub_apex20_path}")

    # 3. Output Sovereign Dual-Shield Apex V20 (95% Apex V20 + 5% Shield V20)
    print("\nGenerating Sovereign Power-Scaled Dual-Shield Apex V20...")
    w_shield = 0.05
    z_apex20 = rl_asym_fixed(apex_v20, alpha=alpha)
    z_shield20 = rl_asym_fixed(sub_shield_v20, alpha=alpha)
    z_dual20 = (1.0 - w_shield) * z_apex20 + w_shield * z_shield20
    dual20_calib = apply_rank_preserving_manifold(z_dual20, zall_te)

    sub_dual20_path = SUB_DIR / "sovereign_power_scaled_quad_apex_v20_submission.csv"
    pd.DataFrame({"id": sample_sub["id"].values, "is_fraud": dual20_calib}).to_csv(sub_dual20_path, index=False)
    print(f"✅ Generated Dual-Shield Apex V20 Submission: {sub_dual20_path}")

    # Also generate the Gold-Standard ZALL_21 triad directly:
    print("\nComputing Gold-Standard ZALL_21+Z3 Manifold directly...")
    zall21_te = compute_zall_21_z3(test, clean_te)
    print(f"  ZALL_21+Z3 Test Coverage : {zall21_te.sum():,} ({zall21_te.mean():.2%})")

    # 4. Sovereign Shield V20 (ZALL_21)
    sub_shield_v20_zall21 = apply_rank_preserving_manifold(r_shield_test, zall21_te)
    sub_shield_z21_path = SUB_DIR / f"sovereign_{cv_tag}_shield_v20_zall21_submission.csv"
    pd.DataFrame({"id": sample_sub["id"].values, "is_fraud": sub_shield_v20_zall21}).to_csv(sub_shield_z21_path, index=False)
    print(f"✅ Generated Shield V20 (ZALL_21) Submission: {sub_shield_z21_path}")

    # 5. Sovereign Apex V20 (ZALL_21)
    m_shield20_z21 = L(sub_shield_v20_zall21)
    m_ensemble_z21 = (0.13 * m_cb + 0.09 * m_exp6 + 0.09 * m_exp7 + 
                      0.09 * m_tabm + 0.07 * m_exp9 + 0.06 * m_pseudo + 
                      0.08 * m_yk + 0.08 * m_bizzi_lgb4 + 0.06 * m_bizzi_glm + 
                      0.06 * m_lgb_l2 + 0.06 * m_ebm_dig + 0.05 * L(test_realmlp_rawdig) + 
                      0.08 * m_shield20_z21)
    median_z21 = np.array([np.median(m_ensemble_z21[band == i]) for i in range(n_bands)])
    within_band_z21 = m_ensemble_z21 - np.interp(percentile, centers, median_z21)
    cand_logit_z21 = score + weight * np.clip(within_band_z21, -clip_val, clip_val)
    apex_v20_zall21 = apply_rank_preserving_manifold(cand_logit_z21, zall21_te)

    sub_apex20_z21_path = SUB_DIR / "sovereign_step_ab_riskband_zall21_pseudo_apex_v20_submission.csv"
    pd.DataFrame({"id": sample_sub["id"].values, "is_fraud": apex_v20_zall21}).to_csv(sub_apex20_z21_path, index=False)
    print(f"✅ Generated Apex V20 (ZALL_21) Submission: {sub_apex20_z21_path}")

    # 6. Sovereign Dual-Shield Apex V20 (ZALL_21)
    z_apex20_z21 = rl_asym_fixed(apex_v20_zall21, alpha=alpha)
    z_shield20_z21 = rl_asym_fixed(sub_shield_v20_zall21, alpha=alpha)
    z_dual20_z21 = (1.0 - w_shield) * z_apex20_z21 + w_shield * z_shield20_z21
    dual20_z21_calib = apply_rank_preserving_manifold(z_dual20_z21, zall21_te)

    sub_dual20_z21_path = SUB_DIR / "sovereign_power_scaled_quad_apex_v20_zall21_submission.csv"
    pd.DataFrame({"id": sample_sub["id"].values, "is_fraud": dual20_z21_calib}).to_csv(sub_dual20_z21_path, index=False)
    print(f"✅ Generated Dual-Shield Apex V20 (ZALL_21) Submission: {sub_dual20_z21_path}")

    # Rank correlation checks against V19
    print("\n--- Rank Correlation Checks Against V19 ---")
    sub_shield_v19 = pd.read_csv(SUB_DIR / "sovereign_cv953148_shield_v19_submission.csv")["is_fraud"].values
    sub_apex_v19 = pd.read_csv(SUB_DIR / "sovereign_step_ab_riskband_zall21_pseudo_apex_v19_submission.csv")["is_fraud"].values
    sub_dual_v19 = pd.read_csv(SUB_DIR / "sovereign_power_scaled_quad_apex_v19_submission.csv")["is_fraud"].values

    print(f"  Shield V20 vs Shield V19 Spearman: {spearmanr(sub_shield_v20, sub_shield_v19)[0]:.7f}")
    print(f"  Apex V20 vs Apex V19 Spearman:     {spearmanr(apex_v20, sub_apex_v19)[0]:.7f}")
    print(f"  Apex V20 vs Shield V20 Spearman:   {spearmanr(apex_v20, sub_shield_v20)[0]:.7f}")
    print(f"  Apex V20 vs Dual V20 Spearman:     {spearmanr(apex_v20, dual20_calib)[0]:.7f}")
    print(f"  Dual V20 vs Dual V19 Spearman:     {spearmanr(dual20_calib, sub_dual_v19)[0]:.7f}")
    print(f"Generation completed in {time.time()-t0:.1f}s.")
    print("=" * 80)

if __name__ == "__main__":
    main()
