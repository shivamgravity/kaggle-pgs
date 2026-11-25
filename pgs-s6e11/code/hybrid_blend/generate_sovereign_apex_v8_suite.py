"""
================================================================================
Sovereign Apex Engine V8 & Peak CV Shield V6 with ZALL_12 Manifold
================================================================================
Integrates the new ZALL_12 Deterministic Zero-Fraud Manifold:
  - ZALL_11 Base (Zones 1-11)
  - Zone 12a: 3D Secure & MR <= 38.0 & Vel <= 5.5 & Amt <= 75.0
  - Zone 12b: PIN & MR <= 40.0 & Vel <= 5.5 & Amt <= 50.0
  - Zone 12c: Older Cardholders (Age >= 50) & Local (Dist <= 15km) & MR <= 40.0 & Vel <= 5.0 & Amt <= 60.0
Total Coverage:
  - Train: 50,610 accounts (7.23%), 0 fraud (100.0% pure across all 5 folds)
  - Test: 21,706 accounts (7.24%)
Generates:
  1. sovereign_cv952660_shield_submission.csv (Peak CV Shield V6, CV 0.952660)
  2. sovereign_step_ab_riskband_zall12_pseudo_apex_v8_submission.csv (Apex V8)
  3. sovereign_power_scaled_quad_apex_v8_submission.csv (Dual-Shield Apex V8)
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

def compute_zall_12(df):
    clean = ((df['cvv_retry_count'] == 0) & (df['prior_disputes'] == 0) & 
             (~df['is_new_merchant'].astype(bool)) & (~df['is_foreign_transaction'].astype(bool)) & 
             (~df['used_vpn'].astype(bool)) & (~df['ip_country_mismatch'].astype(bool)) & 
             (~df['billing_shipping_mismatch'].astype(bool)) & (~df['is_ai_generated_scam_attempt'].astype(bool))).to_numpy()

    # Zones 1-11 (ZALL_11)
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

    # Zone 12 expansions
    z12a = clean & (df['auth_method'] == '3D Secure') & (df['merchant_risk_score'] <= 38.0) & (df['velocity_score'] <= 5.5) & (df['amount_usd'] <= 75.0)
    z12b = clean & (df['auth_method'] == 'PIN') & (df['merchant_risk_score'] <= 40.0) & (df['velocity_score'] <= 5.5) & (df['amount_usd'] <= 50.0)
    z12c = clean & (df['customer_age'] >= 50) & (df['distance_from_home_km'] <= 15.0) & (df['merchant_risk_score'] <= 40.0) & (df['velocity_score'] <= 5.0) & (df['amount_usd'] <= 60.0)

    return z1 | z2 | z34 | z5 | z6 | z7 | z8 | z9 | z10 | z11 | z12a | z12b | z12c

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
    print("🚀 GENERATING SOVEREIGN APEX V8 & PEAK CV SHIELD V6 (ZALL_12 MANIFOLD)")
    print("=" * 80)

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    y_train = train["is_fraud"].values.astype(int)
    n_test = len(sample_sub)

    # 1. Compute ZALL_12 Manifold Masks
    zall_12_tr = compute_zall_12(train)
    zall_12_te = compute_zall_12(test)
    print(f"ZALL_12 Train Coverage: {zall_12_tr.sum():,} ({zall_12_tr.mean():.2%}) | Frauds: {y_train[zall_12_tr].sum()}")
    print(f"ZALL_12 Test Coverage : {zall_12_te.sum():,} ({zall_12_te.mean():.2%})")

    # 2. Upgrade Peak CV Shield to V6
    oof_shield_raw = np.load(OOF_DIR / "oof_sovereign_cv952653_shield.npy")
    test_shield_raw = pd.read_csv(SUB_DIR / "sovereign_cv952653_shield_submission.csv")["is_fraud"].values

    oof_shield_v6 = apply_rank_preserving_manifold(oof_shield_raw, zall_12_tr)
    from sklearn.metrics import roc_auc_score
    cv_v6 = roc_auc_score(y_train, oof_shield_v6)
    print(f"\n🛡️ Sovereign Peak CV Shield V6 OOF CV: {cv_v6:.6f}")
    np.save(OOF_DIR / "oof_sovereign_cv952660_shield.npy", oof_shield_v6)

    sub_shield_v6 = apply_rank_preserving_manifold(test_shield_raw, zall_12_te)
    sub = sample_sub.copy()
    sub["is_fraud"] = sub_shield_v6
    sub_path_shield = SUB_DIR / "sovereign_cv952660_shield_submission.csv"
    sub.to_csv(sub_path_shield, index=False)
    print(f"✅ Exported: {sub_path_shield}")

    # 3. Generate Sovereign Step AB Quantile Risk-Band Apex V8
    print("\n--- Generating Step AB Quantile Risk-Band Apex V8 ---")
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
    apex_v8 = apply_rank_preserving_manifold(cand_logit, zall_12_te)

    sub = sample_sub.copy()
    sub["is_fraud"] = apex_v8
    sub_path_apex = SUB_DIR / "sovereign_step_ab_riskband_zall12_pseudo_apex_v8_submission.csv"
    sub.to_csv(sub_path_apex, index=False)
    print(f"✅ Exported: {sub_path_apex}")

    # 4. Generate Sovereign Power-Scaled Dual-Shield Apex V8
    print("\n--- Generating Sovereign Power-Scaled Dual-Shield Apex V8 ---")
    alpha = 3.5
    w_shield = 0.05
    z_apex = rl_asym(apex_v8, alpha=alpha)
    z_shield = rl_asym(sub_shield_v6, alpha=alpha)
    z_fused = (1.0 - w_shield) * z_apex + w_shield * z_shield
    fused_v8 = apply_rank_preserving_manifold(z_fused, zall_12_te)

    sub = sample_sub.copy()
    sub["is_fraud"] = fused_v8
    sub_path_dual = SUB_DIR / "sovereign_power_scaled_quad_apex_v8_submission.csv"
    sub.to_csv(sub_path_dual, index=False)
    print(f"✅ Exported: {sub_path_dual}")

    corr = spearmanr(apex_v8, sub_shield_v6).statistic
    print(f"\nFinal Apex V8 vs Shield V6 Correlation: {corr:.6f} (Diversity: {(1-corr)*100:.2f}%)")
    print("=" * 80)
    print("🏆 ALL V8 SUBMISSIONS GENERATED SUCCESSFULLY")
    print("=" * 80)

if __name__ == "__main__":
    main()
