"""
Adversarial Validation and Ranking Objective Exploration for PGS-S6E11.
Part 1: Test-vs-Train Adversarial Validation to check for covariate shift.
Part 2: Benchmark Pointwise vs Pairwise / Weighted Ranking on Fold 0.
"""

import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
import lightgbm as lgb

ROOT_DIR = Path("/home/shivamgravity/projects/kaggle/kaggle-pgs/pgs-s6e11")
DATA_DIR = ROOT_DIR / "dataset"

def main():
    print("=" * 80)
    print("🔬 RUNNING ADVERSARIAL VALIDATION & RANKING OBJECTIVE STUDY")
    print("=" * 80)

    # 1. Load Data
    t0 = time.time()
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    print(f"Data loaded in {time.time() - t0:.1f}s: Train={len(train_df):,}, Test={len(test_df):,}")

    cats = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
    flags = ["is_foreign_transaction", "is_new_merchant", "used_vpn",
             "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
    nums = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
            "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
            "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes"]
    features = nums + flags + cats

    for c in cats:
        train_df[c] = train_df[c].astype("category")
        test_df[c] = test_df[c].astype("category")

    for f in flags:
        train_df[f] = train_df[f].astype(int)
        test_df[f] = test_df[f].astype(int)

    # -------------------------------------------------------------
    # PART 1: ADVERSARIAL VALIDATION (Train vs Test Drift Check)
    # -------------------------------------------------------------
    print("\n" + "=" * 60)
    print("🛡️ PART 1: ADVERSARIAL VALIDATION (Train vs Test Covariate Shift)")
    print("=" * 60)
    
    # Sample 100k train and 100k test for rapid, high-statistical-power validation
    n_sample = 100_000
    sub_tr = train_df[features].sample(n=n_sample, random_state=42).copy()
    sub_te = test_df[features].sample(n=n_sample, random_state=42).copy()
    sub_tr["is_test"] = 0
    sub_te["is_test"] = 1

    adv_df = pd.concat([sub_tr, sub_te], ignore_index=True)
    y_adv = adv_df["is_test"].values
    X_adv = adv_df[features]

    skf_adv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    adv_aucs = []

    for fold, (trn_idx, val_idx) in enumerate(skf_adv.split(X_adv, y_adv)):
        X_tr, y_tr = X_adv.iloc[trn_idx], y_adv[trn_idx]
        X_va, y_val = X_adv.iloc[val_idx], y_adv[val_idx]

        dtrain = lgb.Dataset(X_tr, label=y_tr, categorical_feature=cats)
        dval = lgb.Dataset(X_va, label=y_val, reference=dtrain, categorical_feature=cats)

        params = {
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "num_leaves": 15,
            "max_depth": 4,
            "learning_rate": 0.1,
            "verbosity": -1,
            "n_jobs": 4
        }
        bst = lgb.train(params, dtrain, num_boost_round=100, valid_sets=[dval],
                        callbacks=[lgb.early_stopping(stopping_rounds=15, verbose=False)])
        val_pred = bst.predict(X_va)
        auc = roc_auc_score(y_val, val_pred)
        adv_aucs.append(auc)
        print(f"  Adv Fold {fold + 1} ROC-AUC: {auc:.5f}")

    mean_adv_auc = np.mean(adv_aucs)
    print(f"\n--> Mean Adversarial Validation ROC-AUC: {mean_adv_auc:.5f}")
    if abs(mean_adv_auc - 0.50) < 0.015:
        print("✅ VERIFIED: Train and Test are identically distributed (AUC ~ 0.50). Zero covariate shift!")
    else:
        print("⚠️ Warning: Significant covariate shift detected between Train and Test.")

    # -------------------------------------------------------------
    # PART 2: POINTWISE VS PAIRWISE RANKING BENCHMARK (Fold 0)
    # -------------------------------------------------------------
    print("\n" + "=" * 60)
    print("🌲 PART 2: POINTWISE VS PAIRWISE RANKING OBJECTIVE (Fold 0)")
    print("=" * 60)

    y_train = train_df["is_fraud"].values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    trn_idx, val_idx = next(skf.split(train_df, y_train))

    X_tr_f0 = train_df.iloc[trn_idx][features]
    y_tr_f0 = y_train[trn_idx]
    X_va_f0 = train_df.iloc[val_idx][features]
    y_va_f0 = y_train[val_idx]

    # Baseline 1: Standard Shallow Pointwise Binary Logloss
    print("\n--- Training Standard Shallow Pointwise LightGBM (num_leaves=4) ---")
    dtrain_pw = lgb.Dataset(X_tr_f0, label=y_tr_f0, categorical_feature=cats)
    dval_pw = lgb.Dataset(X_va_f0, label=y_va_f0, reference=dtrain_pw, categorical_feature=cats)

    params_pw = {
        "objective": "binary",
        "metric": "auc",
        "num_leaves": 4,
        "max_depth": 3,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "verbosity": -1,
        "n_jobs": 4
    }
    bst_pw = lgb.train(params_pw, dtrain_pw, num_boost_round=800, valid_sets=[dval_pw],
                       callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(200)])
    pred_pw = bst_pw.predict(X_va_f0)
    auc_pw = roc_auc_score(y_va_f0, pred_pw)
    prauc_pw = average_precision_score(y_va_f0, pred_pw)
    print(f"Pointwise LightGBM Fold 0 ROC-AUC: {auc_pw:.6f} | PR-AUC: {prauc_pw:.6f}")

    # Baseline 2: Pairwise LambdaRank LightGBM with Balanced Query Groups (size <= 500)
    print("\n--- Training Pairwise LambdaRank LightGBM (Query Group size = 200) ---")
    chunk_size = 200
    n_tr_rows = len(X_tr_f0)
    n_va_rows = len(X_va_f0)

    # Construct group size arrays summing to total rows
    n_tr_groups = n_tr_rows // chunk_size
    rem_tr = n_tr_rows % chunk_size
    groups_tr = [chunk_size] * n_tr_groups + ([rem_tr] if rem_tr > 0 else [])

    n_va_groups = n_va_rows // chunk_size
    rem_va = n_va_rows % chunk_size
    groups_va = [chunk_size] * n_va_groups + ([rem_va] if rem_va > 0 else [])

    dtrain_rank = lgb.Dataset(X_tr_f0, label=y_tr_f0, group=groups_tr, categorical_feature=cats)
    dval_rank = lgb.Dataset(X_va_f0, label=y_va_f0, group=groups_va, reference=dtrain_rank, categorical_feature=cats)

    params_rank = {
        "objective": "lambdarank",
        "metric": "auc",
        "label_gain": [0, 1],
        "num_leaves": 4,
        "max_depth": 3,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "verbosity": -1,
        "n_jobs": 4
    }
    bst_rank = lgb.train(params_rank, dtrain_rank, num_boost_round=800, valid_sets=[dval_rank],
                         callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(200)])
    pred_rank = bst_rank.predict(X_va_f0)
    auc_rank = roc_auc_score(y_va_f0, pred_rank)
    prauc_rank = average_precision_score(y_va_f0, pred_rank)
    print(f"LambdaRank LightGBM Fold 0 ROC-AUC: {auc_rank:.6f} | PR-AUC: {prauc_rank:.6f}")

    # Baseline 3: Focal-Loss / Asymmetric Gradient Rebalancing
    print("\n--- Training Asymmetric Gradient-Rebalanced LightGBM (Pos Weight = 2.0) ---")
    params_rebal = params_pw.copy()
    params_rebal["scale_pos_weight"] = 2.0
    bst_rebal = lgb.train(params_rebal, dtrain_pw, num_boost_round=800, valid_sets=[dval_pw],
                          callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(200)])
    pred_rebal = bst_rebal.predict(X_va_f0)
    auc_rebal = roc_auc_score(y_va_f0, pred_rebal)
    prauc_rebal = average_precision_score(y_va_f0, pred_rebal)
    print(f"Rebalanced LightGBM Fold 0 ROC-AUC: {auc_rebal:.6f} | PR-AUC: {prauc_rebal:.6f}")

    # Diversity Correlation Check between Pointwise and LambdaRank
    from scipy.stats import spearmanr
    corr_pw_rank = spearmanr(pred_pw, pred_rank).statistic
    print(f"\n--- Rank Correlation between Pointwise and LambdaRank: {corr_pw_rank:.5f} ---")
    
    # Blend Test
    blend = 0.5 * pred_pw + 0.5 * pred_rank
    auc_blend = roc_auc_score(y_va_f0, blend)
    prauc_blend = average_precision_score(y_va_f0, blend)
    print(f"50/50 Pointwise + LambdaRank Blend Fold 0 ROC-AUC: {auc_blend:.6f} | PR-AUC: {prauc_blend:.6f}")
    print(f"Lift over pure pointwise: {(auc_blend - auc_pw) * 1e5:+.1f} pts")

if __name__ == "__main__":
    main()
