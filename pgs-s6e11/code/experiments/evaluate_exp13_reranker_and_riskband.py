"""
================================================================================
Evaluation: Quantile Risk-Band Conditioning & Integration for Exp 13
================================================================================
"""

import time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from scipy.special import logit
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "dataset"
SUB_DIR = ROOT_DIR / "submission"
CATBOOST_DIR = ROOT_DIR / "code" / "catboost_gpu_v2" / "output"
EXP6_DIR = ROOT_DIR / "code" / "exp6_multi_shallow_boosters" / "output"
EXP7_DIR = ROOT_DIR / "code" / "exp7_neural_margin_embeddings" / "output"
TABM_DIR = ROOT_DIR / "code" / "tabm_gpu_v3" / "output"
EXP9_DIR = ROOT_DIR / "code" / "exp9_stealth_fraud_specialist" / "output"
EXP12_DIR = ROOT_DIR / "code" / "experiments" / "exp12_output"
EXP13_DIR = ROOT_DIR / "code" / "experiments" / "exp13_output"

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
    print("🔬 EVALUATION: QUANTILE RISK-BAND CONDITIONING & EXP 13 INTEGRATION")
    print("=" * 80)

    train = pd.read_csv(DATA_DIR / "train.csv")
    y = train["is_fraud"].values.astype(int)
    n_train = len(train)

    # 1. ZALL_11 Manifold
    clean = ((train['cvv_retry_count'] == 0) & (train['prior_disputes'] == 0) & 
             (~train['is_new_merchant'].astype(bool)) & (~train['is_foreign_transaction'].astype(bool)) & 
             (~train['used_vpn'].astype(bool)) & (~train['ip_country_mismatch'].astype(bool)) & 
             (~train['billing_shipping_mismatch'].astype(bool)) & (~train['is_ai_generated_scam_attempt'].astype(bool))).to_numpy()

    zone1 = train['merchant_risk_score'].to_numpy() < 13.1
    zone2 = (train['velocity_score'].to_numpy() <= 4.1) & (train['merchant_risk_score'].to_numpy() <= 20.0)
    zone34 = clean & (((train['velocity_score'].to_numpy() <= 4.1) & (train['merchant_risk_score'].to_numpy() <= 33.8)) |
                      ((train['velocity_score'].to_numpy() <= 6.0) & (train['merchant_risk_score'].to_numpy() <= 25.0)))
    zone5 = clean & (train['velocity_score'].to_numpy() <= 5.0) & (train['merchant_risk_score'].to_numpy() <= 35.0) & (train['amount_usd'].to_numpy() <= 30.0)
    zone6 = clean & (train['velocity_score'].to_numpy() <= 5.0) & (train['merchant_risk_score'].to_numpy() <= 40.0) & (train['amount_usd'].to_numpy() <= 40.0) & (train['txn_count_last_24h'].to_numpy() <= 1)
    zone7 = clean & (train['velocity_score'].to_numpy() <= 4.0) & (train['merchant_risk_score'].to_numpy() <= 42.0) & (train['amount_usd'].to_numpy() <= 50.0) & (train['txn_count_last_24h'].to_numpy() <= 1)
    zone8 = clean & (train['card_age_months'] >= 48) & (train['merchant_risk_score'] <= 38.0) & (train['velocity_score'] <= 5.0) & (train['amount_usd'] <= 45.0)
    zone9 = clean & (train['velocity_score'] <= 5.0) & (train['merchant_risk_score'] <= 40.0) & (train['amount_usd'] <= 60.0) & (train['txn_count_last_24h'] <= 1)
    card_opened_age = train['customer_age'].to_numpy() - (train['card_age_months'].to_numpy() / 12.0)
    zone10 = clean & (card_opened_age < 18.0) & (train['merchant_risk_score'].to_numpy() <= 35.0) & (train['velocity_score'].to_numpy() <= 7.0)
    zone11 = clean & (train['distance_from_home_km'].to_numpy() <= 10.0) & (train['merchant_risk_score'].to_numpy() <= 38.0) & (train['velocity_score'].to_numpy() <= 4.0) & (train['amount_usd'].to_numpy() <= 50.0)

    zall_11 = zone1 | zone2 | zone34 | zone5 | zone6 | zone7 | zone8 | zone9 | zone10 | zone11

    # Baseline Shield V5
    shield_v5 = np.load(ROOT_DIR / "oof_preds" / "oof_sovereign_cv952653_shield.npy")
    base_auc = roc_auc_score(y, shield_v5)
    print(f"Base Sovereign Shield V5 OOF AUC: {base_auc:.6f}")

    # Load 7 components
    m_cb = L(np.load(CATBOOST_DIR / "oof_catboost_gpu_v2.npy"))
    m_exp6 = L(np.load(EXP6_DIR / "oof_exp6_tri_blend_cal.npy"))
    m_exp7 = L(np.load(EXP7_DIR / "oof_exp7_neural.npy"))
    m_tabm = L(np.load(TABM_DIR / "oof_tabm_pwl_v3.npy"))
    m_exp9 = L(np.load(EXP9_DIR / "oof_stealth_specialist_cal.npy"))
    m_exp12 = L(np.load(EXP12_DIR / "oof_pseudo_lgb.npy"))
    m_exp13 = L(np.load(EXP13_DIR / "oof_inverted_risk_lgb.npy"))

    score = L(shield_v5)

    def eval_reranker(ensemble_m, name, weight=0.028, clip_val=0.55, n_bands=40):
        percentile = (rankdata(score) - 0.5) / n_train
        band = np.minimum((percentile * n_bands).astype(int), n_bands - 1)
        centers = (np.arange(n_bands) + 0.5) / n_bands

        median = np.array([np.median(ensemble_m[band == i]) for i in range(n_bands)])
        within_band = ensemble_m - np.interp(percentile, centers, median)

        cand_logit = score + weight * np.clip(within_band, -clip_val, clip_val)
        cand_preds = apply_rank_preserving_manifold(cand_logit, zall_11)
        auc = roc_auc_score(y, cand_preds)
        print(f"  {name:<38}: AUC = {auc:.6f} (Lift: {(auc - base_auc)*1e5:+.2f} pts)")
        return auc

    print("\n--- Test Reranker Formulations ---")
    # Config A: Baseline 6-paradigm (with Exp 12)
    ens_v7 = (0.25 * m_cb + 0.20 * m_exp6 + 0.20 * m_exp7 + 
              0.15 * m_tabm + 0.10 * m_exp9 + 0.10 * m_exp12)
    auc_v7 = eval_reranker(ens_v7, "Config A: Baseline 6-Paradigm (Exp 12)")

    # Config B: Replace Exp 12 with Exp 13
    ens_exp13 = (0.25 * m_cb + 0.20 * m_exp6 + 0.20 * m_exp7 + 
                 0.15 * m_tabm + 0.10 * m_exp9 + 0.10 * m_exp13)
    auc_b = eval_reranker(ens_exp13, "Config B: 6-Paradigm with Exp 13")

    # Config C: 7-Paradigm balanced (split pseudo & inverted risk 5% + 5%)
    ens_7p = (0.25 * m_cb + 0.20 * m_exp6 + 0.20 * m_exp7 + 
              0.15 * m_tabm + 0.10 * m_exp9 + 0.05 * m_exp12 + 0.05 * m_exp13)
    auc_c = eval_reranker(ens_7p, "Config C: 7-Paradigm (5% Exp12 + 5% Exp13)")

    # Config D: 7-Paradigm (8% Exp 13 + 7% Exp 12, slightly reduced trees)
    ens_7p_tuned = (0.22 * m_cb + 0.18 * m_exp6 + 0.18 * m_exp7 + 
                    0.14 * m_tabm + 0.10 * m_exp9 + 0.09 * m_exp12 + 0.09 * m_exp13)
    auc_d = eval_reranker(ens_7p_tuned, "Config D: 7-Paradigm Tuned (9% Exp12 + 9% Exp13)")

    # Weight and Clip grid search for Config B / C
    print("\n--- Hyperparameter Grid Search (Weight & Clip on Config B vs C) ---")
    for ens, label in [(ens_exp13, "Config B (Exp13)"), (ens_7p, "Config C (7-Paradigm)")]:
        best_auc = 0
        best_cfg = None
        for w in [0.015, 0.020, 0.025, 0.028, 0.035]:
            for c in [0.40, 0.55, 0.70]:
                percentile = (rankdata(score) - 0.5) / n_train
                band = np.minimum((percentile * 40).astype(int), 39)
                centers = (np.arange(40) + 0.5) / 40
                median = np.array([np.median(ens[band == i]) for i in range(40)])
                within_band = ens - np.interp(percentile, centers, median)
                cand_preds = apply_rank_preserving_manifold(score + w * np.clip(within_band, -c, c), zall_11)
                auc = roc_auc_score(y, cand_preds)
                if auc > best_auc:
                    best_auc = auc
                    best_cfg = (w, c)
        print(f"Best {label}: weight={best_cfg[0]}, clip={best_cfg[1]} -> AUC = {best_auc:.6f} (Lift: {(best_auc - base_auc)*1e5:+.2f} pts)")

if __name__ == "__main__":
    main()
