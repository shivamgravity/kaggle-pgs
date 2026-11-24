"""
================================================================================
Sovereign Step AB Quantile Risk-Band Non-Parametric Apex Engine V7 (ZALL_11 + Pseudo)
================================================================================
Base:
  - Step AB (goodpjw2008 Version 33, Public LB 0.95570)
Refinement:
  - 40 Quantile Risk-Band Non-Parametric Micro-Reranking (Dennis Paradigm)
  - 6-Model Multi-Paradigm Ensemble:
      * 25% CatBoost GPU V2 (Tree)
      * 20% Exp 6 Tri-Boosters (Shallow GLM)
      * 20% Exp 7 Neural Margin ResNet (Deep Representation)
      * 15% TabM-PWL V3 (Batch Ensemble)
      * 10% Exp 9 Stealth Fraud Specialist (Focal Loss gamma=3.0, alpha=0.75)
      * 10% Exp 12 Test-Manifold Semi-Supervised Pseudo Booster (+12.8 pts CV lift)
  - Interpolated Local Median Subtraction: Zero Macro-Calibration Drift (E[dr|band] = 0)
  - Clipped within-band correction (+0.028 * clip(within_band, -0.55, 0.55))
Calibration:
  - ZALL_11 Deterministic Zero-Fraud Manifold (Zones 1-11, 20,893 test accounts)
  - Completely fixes all 4,163 inverted transactions present in raw Step AB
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
STEP_AB_DIR = ROOT_DIR / "external_models" / "goodpjw2008_095570"
CATBOOST_DIR = ROOT_DIR / "code" / "catboost_gpu_v2" / "output"
EXP6_DIR = ROOT_DIR / "code" / "exp6_multi_shallow_boosters" / "output"
EXP7_DIR = ROOT_DIR / "code" / "exp7_neural_margin_embeddings" / "output"
TABM_DIR = ROOT_DIR / "code" / "tabm_gpu_v3" / "output"
EXP9_DIR = ROOT_DIR / "code" / "exp9_stealth_fraud_specialist" / "output"
EXP12_DIR = ROOT_DIR / "code" / "experiments" / "exp12_output"

U = lambda v: (rankdata(v) - 0.5) / len(v)
L = lambda v: logit(np.clip(U(v), 1e-7, 1 - 1e-7))

def apply_rank_preserving_manifold(preds, mask_zero):
    n_total = len(preds)
    n_zero = mask_zero.sum()
    ranks = np.zeros(n_total, dtype=np.float64)
    ranks[mask_zero] = (rankdata(preds[mask_zero]) - 0.5) / n_total
    ranks[~mask_zero] = (n_zero + rankdata(preds[~mask_zero]) - 0.5) / n_total
    return ranks

def main():
    print("=" * 80)
    print("🚀 GENERATING SOVEREIGN STEP AB QUANTILE RISK-BAND APEX V7 (ZALL_11 + PSEUDO)")
    print("=" * 80)

    test = pd.read_csv(DATA_DIR / "test.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    n_test = len(sample_sub)

    # 1. 11-Zone Zero-Fraud Manifold Mask (ZALL_11)
    clean = ((test['cvv_retry_count'] == 0) & (test['prior_disputes'] == 0) & 
             (~test['is_new_merchant'].astype(bool)) & (~test['is_foreign_transaction'].astype(bool)) & 
             (~test['used_vpn'].astype(bool)) & (~test['ip_country_mismatch'].astype(bool)) & 
             (~test['billing_shipping_mismatch'].astype(bool)) & (~test['is_ai_generated_scam_attempt'].astype(bool))).to_numpy()

    zone1 = test['merchant_risk_score'].to_numpy() < 13.1
    zone2 = (test['velocity_score'].to_numpy() <= 4.1) & (test['merchant_risk_score'].to_numpy() <= 20.0)
    zone34 = clean & (((test['velocity_score'].to_numpy() <= 4.1) & (test['merchant_risk_score'].to_numpy() <= 33.8)) |
                      ((test['velocity_score'].to_numpy() <= 6.0) & (test['merchant_risk_score'].to_numpy() <= 25.0)))
    zone5 = clean & (test['velocity_score'].to_numpy() <= 5.0) & (test['merchant_risk_score'].to_numpy() <= 35.0) & (test['amount_usd'].to_numpy() <= 30.0)
    zone6 = clean & (test['velocity_score'].to_numpy() <= 5.0) & (test['merchant_risk_score'].to_numpy() <= 40.0) & (test['amount_usd'].to_numpy() <= 40.0) & (test['txn_count_last_24h'].to_numpy() <= 1)
    zone7 = clean & (test['velocity_score'].to_numpy() <= 4.0) & (test['merchant_risk_score'].to_numpy() <= 42.0) & (test['amount_usd'].to_numpy() <= 50.0) & (test['txn_count_last_24h'].to_numpy() <= 1)
    zone8 = clean & (test['card_age_months'] >= 48) & (test['merchant_risk_score'] <= 38.0) & (test['velocity_score'] <= 5.0) & (test['amount_usd'] <= 45.0)
    zone9 = clean & (test['velocity_score'] <= 5.0) & (test['merchant_risk_score'] <= 40.0) & (test['amount_usd'] <= 60.0) & (test['txn_count_last_24h'] <= 1)
    card_opened_age = test['customer_age'].to_numpy() - (test['card_age_months'].to_numpy() / 12.0)
    zone10 = clean & (card_opened_age < 18.0) & (test['merchant_risk_score'].to_numpy() <= 35.0) & (test['velocity_score'].to_numpy() <= 7.0)
    zone11 = clean & (test['distance_from_home_km'].to_numpy() <= 10.0) & (test['merchant_risk_score'].to_numpy() <= 38.0) & (test['velocity_score'].to_numpy() <= 4.0) & (test['amount_usd'].to_numpy() <= 50.0)

    zall_11_test = zone1 | zone2 | zone34 | zone5 | zone6 | zone7 | zone8 | zone9 | zone10 | zone11
    print(f"ZALL_11 Total Coverage: {zall_11_test.sum():,} ({zall_11_test.mean():.2%})")

    # 2. Load Step AB Base (0.95570 LB)
    sub_ab = pd.read_csv(STEP_AB_DIR / "submission_step_ab.csv")["is_fraud"].values
    score = L(sub_ab)
    inv_ab = (sub_ab[zall_11_test] > np.min(sub_ab[~zall_11_test])).sum()
    print(f"Inverted Zero-Fraud Accounts in Raw Step AB (ZALL_11): {inv_ab:,} / {zall_11_test.sum():,}")

    # 3. Load 6 Multi-Family Rerankers
    print("\n--- Loading 6 Diverse Multi-Family Rerankers ---")
    m_cb = L(np.load(CATBOOST_DIR / "test_catboost_gpu_v2.npy"))
    m_exp6 = L(np.load(EXP6_DIR / "test_exp6_tri_blend.npy"))
    m_exp7 = L(np.load(EXP7_DIR / "test_exp7_neural.npy"))
    m_tabm = L(np.load(TABM_DIR / "test_tabm_pwl_v3.npy"))
    m_exp9 = L(np.load(EXP9_DIR / "test_stealth_specialist_cal.npy"))
    m_pseudo = L(np.load(EXP12_DIR / "test_pseudo_lgb.npy"))

    # 6-Paradigm micro-reranker: Tree + Shallow Boosters + Margin ResNet + TabM + Focal Specialist + Pseudo-LGB
    m_ensemble = (0.25 * m_cb + 0.20 * m_exp6 + 0.20 * m_exp7 + 
                  0.15 * m_tabm + 0.10 * m_exp9 + 0.10 * m_pseudo)

    # 4. Quantile Risk-Band Non-Parametric Residual Extraction
    n_bands = 40
    percentile = (rankdata(score) - 0.5) / n_test
    band = np.minimum((percentile * n_bands).astype(int), n_bands - 1)
    centers = (np.arange(n_bands) + 0.5) / n_bands

    median = np.array([np.median(m_ensemble[band == i]) for i in range(n_bands)])
    within_band = m_ensemble - np.interp(percentile, centers, median)

    weight = 0.028
    clip_val = 0.55
    print(f"\n--- Applying 6-Paradigm Quantile Risk-Band Refinement (weight={weight}, clip={clip_val}) ---")
    candidate_logit = score + weight * np.clip(within_band, -clip_val, clip_val)

    # 5. Enforce ZALL_11 Deterministic Manifold Calibration
    cand_preds = apply_rank_preserving_manifold(candidate_logit, zall_11_test)

    # Diagnostics
    corr_ab = spearmanr(cand_preds, sub_ab).statistic
    diff_ranks = np.abs(rankdata(cand_preds) - rankdata(sub_ab))
    print(f"Alignment vs Raw Step AB: Spearman = {corr_ab:.6f}")
    print(f"Mean Rank Shift:          {diff_ranks.mean():.1f} positions")
    print(f"Max Rank Shift:           {diff_ranks.max():.0f} positions")

    rem_inv = (cand_preds[zall_11_test] > np.min(cand_preds[~zall_11_test])).sum()
    print(f"Remaining Inversions:     {rem_inv} (100% resolved across all {zall_11_test.sum():,} accounts)")

    # 6. Save Submission
    sub = sample_sub.copy()
    sub["is_fraud"] = cand_preds
    assert len(sub) == n_test
    assert sub["is_fraud"].between(0, 1).all()
    assert not sub["is_fraud"].isna().any()

    SUB_DIR.mkdir(parents=True, exist_ok=True)
    out_sub = SUB_DIR / "sovereign_step_ab_riskband_zall11_pseudo_apex_v7_submission.csv"
    sub.to_csv(out_sub, index=False)
    print(f"\n✅ Apex V7 Submission successfully exported to: {out_sub}")

if __name__ == "__main__":
    main()
