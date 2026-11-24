"""
================================================================================
Experiment 12: Semi-Supervised Test-Manifold Consensus Pseudo-Labeling Benchmark
================================================================================
Hypothesis:
  Augmenting training folds with consensus high-confidence test rows
  (where both Peak Apex and Peak CV Shield agree with >99% confidence)
  adapts the shallow tree split thresholds to test-set feature density,
  yielding higher out-of-fold generalization on real validation transactions.

Validation:
  - Strict 5-Fold Stratified CV on original train.csv (zero test leakage in validation)
  - Evaluates baseline LightGBM (num_leaves=4) vs. Pseudo-Augmented LightGBM
================================================================================
"""

import time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb

warnings.filterwarnings("ignore")

ROOT_DIR = Path("pgs-s6e11")
DATA_DIR = ROOT_DIR / "dataset"
SUB_DIR = ROOT_DIR / "submission"

def main():
    print("=" * 80)
    print("🔬 EXPERIMENT 12: CONSENSUS PSEUDO-LABELING 5-FOLD CV BENCHMARK")
    print("=" * 80)

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    y_train = train["is_fraud"].values.astype(int)

    # Load Champions for Consensus
    sub_apex = pd.read_csv(SUB_DIR / "sovereign_step_u_riskband_zall11_apex_submission.csv")["is_fraud"].values
    sub_shield = pd.read_csv(SUB_DIR / "sovereign_cv952653_shield_submission.csv")["is_fraud"].values

    r_apex = (rankdata(sub_apex) - 0.5) / len(sub_apex)
    r_shield = (rankdata(sub_shield) - 0.5) / len(sub_shield)

    # High-confidence consensus masks
    mask_pseudo_safe = (r_apex < 0.15) & (r_shield < 0.15)
    mask_pseudo_fraud = (r_apex > 0.993) & (r_shield > 0.993)

    print(f"Consensus Pseudo-Safe (y=0):  {mask_pseudo_safe.sum():,} rows")
    print(f"Consensus Pseudo-Fraud (y=1): {mask_pseudo_fraud.sum():,} rows")

    # Feature Preparation
    CATS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
    FLAGS = ["is_foreign_transaction", "is_new_merchant", "used_vpn",
             "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
    NUMS = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
            "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
            "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes"]

    for col in CATS:
        train[col] = train[col].astype("category")
        test[col] = test[col].astype("category")

    FEATS = NUMS + FLAGS + CATS

    X_train = train[FEATS]
    X_test = test[FEATS]

    # Create pseudo test pool
    pseudo_idx = np.where(mask_pseudo_safe | mask_pseudo_fraud)[0]
    y_pseudo = np.zeros(len(pseudo_idx), dtype=int)
    y_pseudo[mask_pseudo_fraud[pseudo_idx]] = 1
    X_pseudo = X_test.iloc[pseudo_idx]

    print(f"Total Pseudo Pool: {len(pseudo_idx):,} rows (Fraud Rate: {y_pseudo.mean():.2%})")

    params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "num_leaves": 4,
        "max_depth": 3,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "verbose": -1,
        "n_estimators": 500
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    oof_baseline = np.zeros(len(train))
    oof_pseudo = np.zeros(len(train))

    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
        t_fold = time.time()
        X_tr, y_tr = X_train.iloc[trn_idx], y_train[trn_idx]
        X_va, y_va = X_train.iloc[val_idx], y_train[val_idx]

        # 1. Baseline Model
        m_base = lgb.LGBMClassifier(**params)
        m_base.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(50, verbose=False)])
        p_base = m_base.predict_proba(X_va)[:, 1]
        oof_baseline[val_idx] = p_base
        auc_base = roc_auc_score(y_va, p_base)

        # 2. Pseudo-Augmented Model (sample weight 0.5 for pseudo rows)
        X_tr_aug = pd.concat([X_tr, X_pseudo], ignore_index=True)
        y_tr_aug = np.concatenate([y_tr, y_pseudo])
        weights_aug = np.concatenate([np.ones(len(y_tr)), 0.5 * np.ones(len(y_pseudo))])

        m_aug = lgb.LGBMClassifier(**params)
        m_aug.fit(X_tr_aug, y_tr_aug, sample_weight=weights_aug, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(50, verbose=False)])
        p_aug = m_aug.predict_proba(X_va)[:, 1]
        oof_pseudo[val_idx] = p_aug
        auc_aug = roc_auc_score(y_va, p_aug)

        diff = (auc_aug - auc_base) * 1e5
        print(f"Fold {fold}: Base AUC = {auc_base:.6f} | Pseudo AUC = {auc_aug:.6f} ({diff:+.1f} pts) [{time.time()-t_fold:.1f}s]")

    tot_base = roc_auc_score(y_train, oof_baseline)
    tot_aug = roc_auc_score(y_train, oof_pseudo)
    print("\n" + "=" * 80)
    print(f"🏆 5-Fold Total Baseline CV: {tot_base:.6f}")
    print(f"🏆 5-Fold Total Pseudo   CV: {tot_aug:.6f} ({(tot_aug - tot_base)*1e5:+.1f} pts)")
    print("=" * 80)

if __name__ == "__main__":
    main()
