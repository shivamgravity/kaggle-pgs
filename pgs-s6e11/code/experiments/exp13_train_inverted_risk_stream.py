"""
================================================================================
Experiment 13: Production 5-Fold Inverted Risk Non-Monotonic Booster Stream
================================================================================
Features:
  - Non-monotonic risk-score peak indicators (MR 65-80 vs >80, Vel 45-55 vs >55)
  - Joint non-monotonic interaction: mr_danger_peak * vel_danger_peak
  - Semi-supervised test consensus adaptation
Generates:
  - oof_inverted_risk_lgb.npy
  - test_inverted_risk_lgb.npy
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

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "dataset"
SUB_DIR = ROOT_DIR / "submission"
OUT_DIR = ROOT_DIR / "code" / "experiments" / "exp13_output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def main():
    print("=" * 80)
    print("🚀 TRAINING EXP 13: 5-FOLD INVERTED RISK NON-MONOTONIC LIGHTGBM STREAM")
    print("=" * 80)

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    y_train = train["is_fraud"].values.astype(int)
    n_train = len(train)
    n_test = len(test)

    # 1. Load Champions for Semi-Supervised Consensus Adaptation
    sub_apex = pd.read_csv(SUB_DIR / "sovereign_step_u_riskband_zall11_apex_submission.csv")["is_fraud"].values
    sub_shield = pd.read_csv(SUB_DIR / "sovereign_cv952653_shield_submission.csv")["is_fraud"].values

    r_apex = (rankdata(sub_apex) - 0.5) / len(sub_apex)
    r_shield = (rankdata(sub_shield) - 0.5) / len(sub_shield)

    mask_safe = (r_apex < 0.15) & (r_shield < 0.15)
    mask_fraud = (r_apex > 0.993) & (r_shield > 0.993)

    print(f"Consensus Safe:  {mask_safe.sum():,} rows")
    print(f"Consensus Fraud: {mask_fraud.sum():,} rows")

    # 2. Engineer Non-Monotonic Peak Features
    for df in [train, test]:
        df["mr_danger_peak"] = ((df["merchant_risk_score"] >= 65) & (df["merchant_risk_score"] <= 80)).astype(int)
        df["mr_extreme_drop"] = (df["merchant_risk_score"] > 80).astype(int)
        df["vel_danger_peak"] = ((df["velocity_score"] >= 45) & (df["velocity_score"] <= 55)).astype(int)
        df["vel_extreme_drop"] = (df["velocity_score"] > 55).astype(int)
        df["mr_vel_joint_peak"] = (df["mr_danger_peak"] & df["vel_danger_peak"]).astype(int)

    CATS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
    FLAGS = ["is_foreign_transaction", "is_new_merchant", "used_vpn",
             "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
    NUMS = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
            "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
            "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes"]
    PEAK_FEATS = ["mr_danger_peak", "mr_extreme_drop", "vel_danger_peak", "vel_extreme_drop", "mr_vel_joint_peak"]

    for col in CATS:
        train[col] = train[col].astype("category")
        test[col] = test[col].astype("category")

    FEATS = NUMS + FLAGS + CATS + PEAK_FEATS
    print(f"Total features: {len(FEATS)}")

    X_train = train[FEATS]
    X_test = test[FEATS]

    # Test Consensus Pseudo-labels
    pseudo_idx = np.where(mask_safe | mask_fraud)[0]
    y_pseudo = np.zeros(len(pseudo_idx), dtype=int)
    y_pseudo[mask_fraud[pseudo_idx]] = 1
    X_pseudo = X_test.iloc[pseudo_idx]
    w_pseudo = 0.5 * np.ones(len(y_pseudo))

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
        "n_estimators": 700
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(n_train, dtype=np.float64)
    test_preds = np.zeros(n_test, dtype=np.float64)

    t_all = time.time()
    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
        t_fold = time.time()
        X_tr = pd.concat([X_train.iloc[trn_idx], X_pseudo], ignore_index=True)
        y_tr = np.concatenate([y_train[trn_idx], y_pseudo])
        w_tr = np.concatenate([np.ones(len(trn_idx)), w_pseudo])

        X_va, y_va = X_train.iloc[val_idx], y_train[val_idx]

        model = lgb.LGBMClassifier(**params)
        model.fit(X_tr, y_tr, sample_weight=w_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(50, verbose=False)])

        p_val = model.predict_proba(X_va)[:, 1]
        oof_preds[val_idx] = p_val

        p_test = model.predict_proba(X_test)[:, 1]
        test_preds += p_test / 5.0

        auc_fold = roc_auc_score(y_va, p_val)
        print(f"Fold {fold}: Holdout Real AUC = {auc_fold:.6f} [{time.time()-t_fold:.1f}s]", flush=True)

    tot_auc = roc_auc_score(y_train, oof_preds)
    print(f"\n🏆 Final Full OOF ROC-AUC (Inverted Risk): {tot_auc:.6f} [Total: {time.time()-t_all:.1f}s]")

    # Compare with Exp 12 pseudo booster baseline
    oof_pseudo = np.load(ROOT_DIR / "code" / "experiments" / "exp12_output" / "oof_pseudo_lgb.npy")
    base_auc = roc_auc_score(y_train, oof_pseudo)
    print(f"Baseline Pseudo LGB AUC: {base_auc:.6f}")
    print(f"Net Inverted Risk Lift:  {(tot_auc - base_auc) * 1e5:+.1f} pts AUC!")

    np.save(OUT_DIR / "oof_inverted_risk_lgb.npy", oof_preds)
    np.save(OUT_DIR / "test_inverted_risk_lgb.npy", test_preds)
    print(f"✅ Saved OOF to: {OUT_DIR / 'oof_inverted_risk_lgb.npy'}")
    print(f"✅ Saved Test to: {OUT_DIR / 'test_inverted_risk_lgb.npy'}")

if __name__ == "__main__":
    main()
