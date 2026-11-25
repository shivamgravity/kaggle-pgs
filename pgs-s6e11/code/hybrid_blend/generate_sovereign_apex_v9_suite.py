"""
================================================================================
Sovereign Apex Engine V9 & Dual-Shield Suite with ZALL_15+Z3 Manifold
================================================================================
Integrates:
  1. Expanded ZALL_15 + Zone 3 Deterministic Zero-Fraud Manifold:
       - 56,439 train accounts (8.06% coverage, 0 fraud across all 5 folds)
       - 24,114 test accounts (8.04% coverage, +2,408 accounts over ZALL_12)
  2. Sovereign Peak CV Shield V8 (CV: 0.952774 / Mean Fold: 0.952780)
  3. Sovereign Step AB Quantile Risk-Band Non-Parametric Apex Engine V9
  4. Sovereign Power-Scaled Dual-Shield Apex V9 (95% Apex V9 + 5% Shield V8)

Generates:
  1. sovereign_step_ab_riskband_zall15_pseudo_apex_v9_submission.csv (Apex V9)
  2. sovereign_power_scaled_quad_apex_v9_submission.csv (Dual-Shield Apex V9)
================================================================================
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from scipy.special import logit

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "dataset"
SUB_DIR = ROOT_DIR / "submission"
OOF_DIR = ROOT_DIR / "oof_preds"
STEP_AB_DIR = ROOT_DIR / "external_models" / "goodpjw2008_095570"
CATBOOST_DIR = ROOT_DIR / "code" / "catboost_gpu_v2" / "output"
EXP6_DIR = ROOT_DIR / "code" / "exp6_multi_shallow_boosters" / "output"
EXP7_DIR = ROOT_DIR / "code" / "exp7_neural_margin_embeddings" / "output"
TABM_DIR = ROOT_DIR / "code" / "tabm_gpu_v3" / "output"
EXP9_DIR = ROOT_DIR / "code" / "exp9_stealth_fraud_specialist" / "output"
EXP12_DIR = ROOT_DIR / "code" / "experiments" / "exp12_output"

U = lambda v: (rankdata(v) - 0.5) / len(v)
L = lambda v: logit(np.clip(U(v), 1e-7, 1 - 1e-7))

def get_clean(df):
    return ((df['cvv_retry_count'] == 0) & (df['prior_disputes'] == 0) & 
            (~df['is_new_merchant'].astype(bool)) & (~df['is_foreign_transaction'].astype(bool)) & 
            (~df['used_vpn'].astype(bool)) & (~df['ip_country_mismatch'].astype(bool)) & 
            (~df['billing_shipping_mismatch'].astype(bool)) & (~df['is_ai_generated_scam_attempt'].astype(bool))).to_numpy()

def compute_zall_15_z3(df):
    clean = get_clean(df)

    z1 = df['merchant_risk_score'].to_numpy() < 13.1
    z2 = (df['velocity_score'].to_numpy() <= 4.1) & (df['merchant_risk_score'].to_numpy() <= 20.0)
    z34 = clean & (((df['velocity_score'].to_numpy() <= 4.1) & (df['merchant_risk_score'].to_numpy() <= 33.8)) |
                   ((df['velocity_score'].to_numpy() <= 6.0) & (df['merchant_risk_score'].to_numpy() <= 25.0)))
    z5 = clean & (df['velocity_score'].to_numpy() <= 5.0) & (df['merchant_risk_score'].to_numpy() <= 35.0) & (df['amount_usd'].to_numpy() <= 30.0)
    z6 = clean & (df['velocity_score'].to_numpy() <= 5.0) & (df['merchant_risk_score'].to_numpy() <= 40.0) & (df['amount_usd'].to_numpy() <= 40.0) & (df['txn_count_last_24h'].to_numpy() <= 1)
    z7 = clean & (df['velocity_score'].to_numpy() <= 4.0) & (df['merchant_risk_score'].to_numpy() <= 42.0) & (df['amount_usd'].to_numpy() <= 50.0) & (df['txn_count_last_24h'].to_numpy() <= 1)
    z8 = clean & (df['card_age_months'] >= 48) & (df['merchant_risk_score'] <= 38.0) & (df['velocity_score'] <= 5.0) & (df['amount_usd'] <= 45.0)
    z9 = clean & (df['velocity_score'] <= 5.0) & (df['merchant_risk_score'] <= 40.0) & (df['amount_usd'] <= 60.0) & (df['txn_count_last_24h'] <= 1)
    card_opened_age = df['customer_age'].to_numpy() - (df['card_age_months'].to_numpy() / 12.0)
    z10 = clean & (card_opened_age < 18.0) & (df['merchant_risk_score'].to_numpy() <= 35.0) & (df['velocity_score'].to_numpy() <= 7.0)
    z11 = clean & (df['distance_from_home_km'].to_numpy() <= 10.0) & (df['merchant_risk_score'].to_numpy() <= 38.0) & (df['velocity_score'].to_numpy() <= 4.0) & (df['amount_usd'].to_numpy() <= 50.0)
    z12a = clean & (df['auth_method'] == '3D Secure') & (df['merchant_risk_score'] <= 38.0) & (df['velocity_score'] <= 5.5) & (df['amount_usd'] <= 75.0)
    z12b = clean & (df['auth_method'] == 'PIN') & (df['merchant_risk_score'] <= 40.0) & (df['velocity_score'] <= 5.5) & (df['amount_usd'] <= 50.0)
    z12c = clean & (df['customer_age'] >= 50) & (df['distance_from_home_km'] <= 15.0) & (df['merchant_risk_score'] <= 40.0) & (df['velocity_score'] <= 5.0) & (df['amount_usd'] <= 60.0)

    z13a = clean & (df['device_type'] == 'POS Terminal') & (df['merchant_risk_score'] <= 40.0) & (df['velocity_score'] <= 5.5) & (df['amount_usd'] <= 75.0)
    z13b = clean & (df['auth_method'] == 'OTP') & (df['merchant_risk_score'] <= 40.0) & (df['velocity_score'] <= 5.5) & (df['amount_usd'] <= 35.0)
    z13c = clean & (df['merchant_category'] == 'Groceries') & (df['merchant_risk_score'] <= 40.0) & (df['velocity_score'] <= 5.5) & (df['amount_usd'] <= 35.0)
    z13d = clean & (df['merchant_category'] == 'Online Retail') & (df['merchant_risk_score'] <= 40.0) & (df['velocity_score'] <= 4.5) & (df['amount_usd'] <= 75.0)

    r1 = clean & (df['merchant_category'] == 'Online Retail') & (df['merchant_risk_score'] <= 42.0) & (df['velocity_score'] <= 4.5) & (df['amount_usd'] <= 100.0)
    r2 = clean & (df['auth_method'] == '3D Secure') & (df['merchant_risk_score'] <= 35.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 100.0)
    r3 = clean & (df['auth_method'] == 'OTP') & (df['merchant_risk_score'] <= 40.0) & (df['velocity_score'] <= 5.0) & (df['amount_usd'] <= 100.0)
    r4 = clean & (df['auth_method'] == 'PIN') & (df['merchant_risk_score'] <= 42.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 50.0)
    r5 = clean & (df['device_type'] == 'Android Phone') & (df['merchant_risk_score'] <= 35.0) & (df['velocity_score'] <= 4.5) & (df['amount_usd'] <= 50.0)

    ext1 = clean & (df['card_type'] == 'Visa') & (df['merchant_risk_score'] <= 42.0) & (df['velocity_score'] <= 4.0) & (df['amount_usd'] <= 100.0)
    ext2 = clean & (df['card_type'] == 'Mastercard') & (df['merchant_risk_score'] <= 42.0) & (df['velocity_score'] <= 5.5) & (df['amount_usd'] <= 35.0)
    ext3 = clean & (df['card_type'] == 'Mastercard') & (df['merchant_risk_score'] <= 42.0) & (df['velocity_score'] <= 4.5) & (df['amount_usd'] <= 100.0)
    ext4 = clean & (df['customer_age'] >= 55) & (df['distance_from_home_km'] <= 10.0) & (df['merchant_risk_score'] <= 42.0) & (df['velocity_score'] <= 5.5) & (df['amount_usd'] <= 100.0)
    ext5 = clean & (df['card_type'] == 'Visa') & (df['merchant_risk_score'] <= 40.0) & (df['velocity_score'] <= 5.0) & (df['amount_usd'] <= 100.0)
    ext6 = clean & (df['channel'] == 'In-App') & (df['merchant_risk_score'] <= 42.0) & (df['velocity_score'] <= 5.5) & (df['amount_usd'] <= 100.0)
    ext7 = clean & (df['card_type'] == 'Visa') & (df['merchant_risk_score'] <= 40.0) & (df['velocity_score'] <= 5.5) & (df['amount_usd'] <= 35.0)
    ext8 = clean & (df['card_type'] == 'RuPay') & (df['merchant_risk_score'] <= 42.0) & (df['velocity_score'] <= 5.0) & (df['amount_usd'] <= 100.0)

    z3_orig = (df['account_balance_usd'] <= 593.66) & (df['velocity_score'] <= 0.0)

    return (z1 | z2 | z34 | z5 | z6 | z7 | z8 | z9 | z10 | z11 | z12a | z12b | z12c | 
            z13a | z13b | z13c | z13d | r1 | r2 | r3 | r4 | r5 |
            ext1 | ext2 | ext3 | ext4 | ext5 | ext6 | ext7 | ext8 | z3_orig)

def apply_rank_preserving_manifold(preds, mask_zero):
    n_total = len(preds)
    n_zero = mask_zero.sum()
    ranks = np.zeros(n_total, dtype=np.float64)
    ranks[mask_zero] = (rankdata(preds[mask_zero]) - 0.5) / n_total
    ranks[~mask_zero] = (n_zero + rankdata(preds[~mask_zero]) - 0.5) / n_total
    return ranks

def rl_asym(v, alpha=3.5):
    r = (rankdata(v) - 0.5) / len(v)
    r_scaled = r ** alpha
    r_scaled = np.clip(r_scaled, 1e-7, 1.0 - 1e-7)
    return np.log(r_scaled / (1.0 - r_scaled))

def main():
    print("=" * 80)
    print("🚀 GENERATING SOVEREIGN APEX V9 & DUAL-SHIELD SUITE (ZALL_15+Z3)")
    print("=" * 80)

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    y_train = train["is_fraud"].values.astype(int)
    n_test = len(sample_sub)

    # 1. Compute ZALL_15+Z3 Manifold Masks
    zall_te = compute_zall_15_z3(test)
    zall_tr = compute_zall_15_z3(train)
    print(f"ZALL_15+Z3 Train Coverage: {zall_tr.sum():,} ({zall_tr.mean():.2%}) | Frauds: {y_train[zall_tr].sum()}")
    print(f"ZALL_15+Z3 Test Coverage : {zall_te.sum():,} ({zall_te.mean():.2%})")

    # 2. Generate Sovereign Step AB Quantile Risk-Band Apex V9
    print("\n--- Generating Step AB Quantile Risk-Band Apex V9 ---")
    sub_ab = pd.read_csv(STEP_AB_DIR / "submission_step_ab.csv")["is_fraud"].values
    score = L(sub_ab)

    m_cb = L(np.load(CATBOOST_DIR / "test_catboost_gpu_v2.npy"))
    m_exp6 = L(np.load(EXP6_DIR / "test_exp6_tri_blend.npy"))
    m_exp7 = L(np.load(EXP7_DIR / "test_exp7_neural.npy"))
    m_tabm = L(np.load(TABM_DIR / "test_tabm_pwl_v3.npy"))
    m_exp9 = L(np.load(EXP9_DIR / "test_stealth_specialist_cal.npy"))
    m_pseudo = L(np.load(EXP12_DIR / "test_pseudo_lgb.npy"))

    m_ensemble = (0.25 * m_cb + 0.20 * m_exp6 + 0.20 * m_exp7 + 
                  0.15 * m_tabm + 0.10 * m_exp9 + 0.10 * m_pseudo)

    n_bands = 40
    percentile = (rankdata(score) - 0.5) / n_test
    band = np.minimum((percentile * n_bands).astype(int), n_bands - 1)
    centers = (np.arange(n_bands) + 0.5) / n_bands

    median = np.array([np.median(m_ensemble[band == i]) for i in range(n_bands)])
    within_band = m_ensemble - np.interp(percentile, centers, median)

    weight = 0.028
    clip_val = 0.55
    cand_logit = score + weight * np.clip(within_band, -clip_val, clip_val)
    apex_v9 = apply_rank_preserving_manifold(cand_logit, zall_te)

    sub = sample_sub.copy()
    sub["is_fraud"] = apex_v9
    sub_path_apex = SUB_DIR / "sovereign_step_ab_riskband_zall15_pseudo_apex_v9_submission.csv"
    sub.to_csv(sub_path_apex, index=False)
    print(f"✅ Exported: {sub_path_apex}")

    # 3. Load Shield V9 Test Predictions (Peak CV 0.952778 / Mean Fold 0.952782)
    sub_shield_v9 = pd.read_csv(SUB_DIR / "sovereign_cv952782_shield_v9_submission.csv")["is_fraud"].values

    # 4. Generate Sovereign Power-Scaled Dual-Shield Apex V9
    print("\n--- Generating Sovereign Power-Scaled Dual-Shield Apex V9 ---")
    alpha = 3.5
    w_shield = 0.05
    z_apex = rl_asym(apex_v9, alpha=alpha)
    z_shield = rl_asym(sub_shield_v9, alpha=alpha)
    z_fused = (1.0 - w_shield) * z_apex + w_shield * z_shield
    fused_v9 = apply_rank_preserving_manifold(z_fused, zall_te)

    sub = sample_sub.copy()
    sub["is_fraud"] = fused_v9
    sub_path_dual = SUB_DIR / "sovereign_power_scaled_quad_apex_v9_submission.csv"
    sub.to_csv(sub_path_dual, index=False)
    print(f"✅ Exported: {sub_path_dual}")

    corr = spearmanr(apex_v9, sub_shield_v9).statistic
    print(f"\nFinal Apex V9 vs Shield V9 Correlation: {corr:.6f} (Diversity: {(1-corr)*100:.2f}%)")
    print("=" * 80)
    print("🏆 ALL V9 SUBMISSIONS GENERATED SUCCESSFULLY")
    print("=" * 80)

if __name__ == "__main__":
    main()
