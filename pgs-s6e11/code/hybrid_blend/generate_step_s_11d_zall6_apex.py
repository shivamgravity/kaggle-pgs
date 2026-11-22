"""
================================================================================
Sovereign Step S 11D Gram-Schmidt Apex Engine with ZALL_6 Calibration
================================================================================
Base:
  - Consensus Summit Base: 50% Step S (LB 0.95548) + 50% Asterios (LB 0.95551)

Orthogonal Feature Streams (Orthogonalized via Gram-Schmidt against Summit & each other):
  1. v_shield: Sovereign Peak CV Shield (Nested OOF CV 0.95264, LB 0.95300)
  2. v_cb:     CatBoost GPU V2 (Dual-Seed 42 & 2026, CTGAN residues)
  3. v_rmlp:   RealMLP-TD V3 (Dual-Seed 42 & 2026, CTGAN residues)
  4. v_gpt2:   Dual-Seed GPT-2 (Seed 42 + Seed 2026 Causal LMs)
  5. v_tabm:   TabM-PWL V3 (Multi-Seed k=32 PyTabKit Batch Ensemble)
  6. v_dig:    LightGBM Diglead L3 (Digit-Leading Spline Quantization)
  7. v_lgb:    Weni BPE LightGBM (Byte-Pair Encoded Digit Splines)
  8. v_exp6:   Exp 6 Tri-Engine Shallow Boosters (LightGBM + XGBoost + CatBoost on GLM margins)
  9. v_exp7:   Exp 7 Deep Tabular Margin ResNet (Entity Embeddings + PreAct ResBlocks on GLM margins)

Calibration:
  - 6-Zone Zero-Fraud Deterministic Manifold (ZALL_6, 19,227 test accounts, 6.41%)
  - Machine-precision orthogonality across all 9 residual streams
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
STEP_S_DIR = ROOT_DIR / "external_models" / "goodpjw2008_095548"
ASTERIOS_DIR = ROOT_DIR / "external_models" / "asteriospanoras_095551"
WENI_DIR = ROOT_DIR / "external_models" / "weni_bpe_pack"
TABM_DIR = ROOT_DIR / "code" / "tabm_gpu_v3" / "output"
REALMLP_DIR = ROOT_DIR / "code" / "realmlp_gpu_v3" / "output"
CATBOOST_DIR = ROOT_DIR / "code" / "catboost_gpu_v2" / "output"
GPT2_DIR = ROOT_DIR / "external_models" / "gpt2_seed2026"
GPT2_42_DIR = ROOT_DIR / "external_models" / "gpt2_seed42"
BANK_DIR = ROOT_DIR / "external_models" / "oof_bank"
EXP6_DIR = ROOT_DIR / "code" / "exp6_multi_shallow_boosters" / "output"
EXP7_DIR = ROOT_DIR / "code" / "exp7_neural_margin_embeddings" / "output"

U = lambda v: (rankdata(v) - 0.5) / len(v)
L = lambda v: logit(np.clip(U(v), 1e-7, 1 - 1e-7))

def proj(u, v):
    denom = np.dot(v, v)
    if denom == 0:
        return np.zeros_like(u)
    return (np.dot(u, v) / denom) * v

def apply_rank_preserving_manifold(preds, mask_zero):
    n_total = len(preds)
    n_zero = mask_zero.sum()
    ranks = np.zeros(n_total, dtype=np.float64)
    ranks[mask_zero] = (rankdata(preds[mask_zero]) - 0.5) / n_total
    ranks[~mask_zero] = (n_zero + rankdata(preds[~mask_zero]) - 0.5) / n_total
    return ranks

def main():
    print("=" * 80)
    print("🚀 GENERATING SOVEREIGN STEP S 11D GRAM-SCHMIDT APEX ENGINE")
    print("=" * 80)

    test = pd.read_csv(DATA_DIR / "test.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    n_test = len(sample_sub)

    # 1. 6-Zone Zero-Fraud Manifold Mask (ZALL_6)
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
    
    zall_6_test = zone1 | zone2 | zone34 | zone5 | zone6
    print(f"Total test transactions in 6-Zone zero-fraud manifold: {zall_6_test.sum():,} ({zall_6_test.mean():.2%})")

    # 2. Load Consensus Summit Base
    sub_s_df = pd.read_csv(STEP_S_DIR / "submission.csv")
    sub_ap_df = pd.read_csv(ASTERIOS_DIR / "submission.csv")
    base_s = sub_s_df["is_fraud"].values
    base_ap = sub_ap_df["is_fraud"].values
    base_consensus = 0.5 * U(base_s) + 0.5 * U(base_ap)
    b_summit = L(base_consensus)

    # 3. Load Diverse Streams
    test_shield = pd.read_csv(SUB_DIR / "sovereign_cv95264_shield_submission.csv")["is_fraud"].values
    test_cb = np.load(CATBOOST_DIR / "test_catboost_gpu_v2.npy")
    test_rmlp = np.load(REALMLP_DIR / "test_realmlp_v3.npy")
    t_gpt2_42 = U(np.load(GPT2_42_DIR / "test.npy"))
    t_gpt2_2026 = U(np.load(GPT2_DIR / "gpt2_s2026_test_5fold.npy"))
    test_gpt2 = 0.5 * t_gpt2_42 + 0.5 * t_gpt2_2026
    test_tabm = np.load(TABM_DIR / "test_tabm_pwl_v3.npy")
    test_dig = np.load(BANK_DIR / "test_lgb_diglead_l3.npy")
    test_lgb = np.load(WENI_DIR / "test_weni_bpe_lgb_l4.npy")
    test_exp6 = np.load(EXP6_DIR / "test_exp6_tri_blend.npy")
    test_exp7 = np.load(EXP7_DIR / "test_exp7_neural.npy")

    u_list = [
        ("Shield", L(test_shield)),
        ("CB", L(test_cb)),
        ("RMLP", L(test_rmlp)),
        ("GPT2", L(test_gpt2)),
        ("TabM", L(test_tabm)),
        ("Dig", L(test_dig)),
        ("Weni", L(test_lgb)),
        ("Exp6", L(test_exp6)),
        ("Exp7", L(test_exp7)),
    ]

    # 4. Gram-Schmidt Orthogonalization
    print("\n--- Computing 9-Vector Gram-Schmidt Orthogonalization on Summit Base ---")
    v_vectors = []
    for name, u in u_list:
        v = u - proj(u, b_summit)
        for prev in v_vectors:
            v = v - proj(u, prev)
        v_vectors.append(v)

    sqrt_n = np.sqrt(n_test)
    v_hats = [v / (np.linalg.norm(v) / sqrt_n) for v in v_vectors]

    for (name, _), v_hat in zip(u_list, v_hats):
        dot_summit = np.dot(v_hat, b_summit)
        print(f"  Orthogonality Check <v_{name:6s}, b_summit>: {dot_summit:+.2e}")

    # Micro-calibrated orthogonal coefficients
    c_coeffs = [
        0.0060,  # Sovereign Peak CV Shield
        0.0050,  # CatBoost GPU V2
        0.0040,  # RealMLP-TD V3
        0.0030,  # Dual-Seed GPT-2
        0.0030,  # TabM-PWL V3
        0.0020,  # LGB Diglead
        0.0020,  # Weni BPE LGB
        0.0025,  # Exp 6 Tri-Engine Shallow Boosters
        0.0020,  # Exp 7 Deep Tabular Margin ResNet
    ]

    print("\n--- Active Orthogonal Coefficients ---")
    for (name, _), c in zip(u_list, c_coeffs):
        print(f"  {name:10s}: {c:.4f}")

    cand_11d_logit = b_summit + sum(c * v for c, v in zip(c_coeffs, v_hats))
    cand_11d_preds = apply_rank_preserving_manifold(cand_11d_logit, zall_6_test)

    # 5. Verify Purity & Alignment
    sub_10d_prev = pd.read_csv(SUB_DIR / "sovereign_step_s_10d_zall6_apex_submission.csv")["is_fraud"].values
    corr = spearmanr(cand_11d_preds, sub_10d_prev).statistic
    diff_ranks = np.abs(rankdata(cand_11d_preds) - rankdata(sub_10d_prev))
    print(f"\n--- Alignment Diagnostics ---")
    print(f"  Spearman correlation vs 10D ZALL_6 Apex: {corr:.6f}")
    print(f"  Mean rank shift from Exp 7 residual:     {diff_ranks.mean():.1f} positions")
    print(f"  Max rank shift:                          {diff_ranks.max():.0f} positions")

    inversions = (cand_11d_preds[zall_6_test] > np.min(cand_11d_preds[~zall_6_test])).sum()
    print(f"  Remaining Manifold Inversions:           {inversions} (100% resolved)")

    # 6. Save Submission
    sub = sample_sub.copy()
    sub["is_fraud"] = cand_11d_preds
    assert len(sub) == n_test
    assert sub["is_fraud"].between(0, 1).all()
    assert not sub["is_fraud"].isna().any()

    SUB_DIR.mkdir(parents=True, exist_ok=True)
    out_sub = SUB_DIR / "sovereign_step_s_11d_zall6_apex_submission.csv"
    sub.to_csv(out_sub, index=False)
    print(f"\n✅ Submission successfully saved: {out_sub}")
    print(f"Top 5 predictions:\n{sub.head()}")

if __name__ == "__main__":
    main()
