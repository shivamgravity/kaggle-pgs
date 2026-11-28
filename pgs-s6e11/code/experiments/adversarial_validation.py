#!/usr/bin/env python3
"""
Adversarial Validation & Distribution Shift Analysis
Predicting Credit Card Fraud (Kaggle PGS S6E11)

Tests whether train and test data come from the same underlying distribution.
If ROC-AUC ~ 0.50, train and test are indistinguishable, confirming that
our zero-fraud manifold and model rankings generalize to the 80% private test set.
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "dataset"

def main():
    t0 = time.time()
    print("=" * 80)
    print("🔬 RUNNING ADVERSARIAL VALIDATION: TRAIN VS TEST DISTRIBUTION SHIFT")
    print("=" * 80)

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    print(f"Train shape: {train.shape} | Test shape: {test.shape}")

    drop_cols = ["id", "is_fraud"]
    feature_cols = [c for c in train.columns if c not in drop_cols]
    print(f"Features evaluated ({len(feature_cols)}): {feature_cols}")

    # Prepare dataset: train=0, test=1
    # Sample 150,000 from train to match test balance
    np.random.seed(42)
    train_sample = train.sample(n=len(test), random_state=42).copy()
    train_sample["is_test"] = 0
    test_sample = test.copy()
    test_sample["is_test"] = 1

    combined = pd.concat([train_sample[feature_cols + ["is_test"]], 
                          test_sample[feature_cols + ["is_test"]]], 
                         axis=0, ignore_index=True)

    # Encode categoricals
    cat_cols = combined.select_dtypes(include=["object"]).columns.tolist()
    for col in cat_cols:
        combined[col] = combined[col].astype("category")

    X = combined[feature_cols]
    y = combined["is_test"].values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(y), dtype=np.float32)
    fold_aucs = []

    params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "learning_rate": 0.1,
        "num_leaves": 31,
        "n_estimators": 100,
        "random_state": 42,
        "n_jobs": 4,
        "verbose": -1
    }

    print("\nTraining 5-Fold Adversarial LightGBM Classifier...")
    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_val, y_val = X.iloc[val_idx], y[val_idx]

        model = lgb.LGBMClassifier(**params)
        model.fit(X_tr, y_tr)

        preds = model.predict_proba(X_val)[:, 1]
        oof_preds[val_idx] = preds
        auc = roc_auc_score(y_val, preds)
        fold_aucs.append(auc)
        print(f"  Fold {fold} Adversarial AUC: {auc:.5f}")

    pooled_auc = roc_auc_score(y, oof_preds)
    mean_auc = np.mean(fold_aucs)
    std_auc = np.std(fold_aucs)

    print("\n" + "=" * 80)
    print("📊 ADVERSARIAL VALIDATION RESULTS:")
    print(f"  Pooled Adversarial ROC-AUC: {pooled_auc:.5f}")
    print(f"  Mean Fold Adversarial AUC:  {mean_auc:.5f} (+/- {std_auc:.5f})")
    
    if pooled_auc < 0.52:
        verdict = "PERFECT ALIGNMENT: Zero covariate shift. Test is completely indistinguishable from Train."
    elif pooled_auc < 0.60:
        verdict = "MILD SHIFT: Negligible feature drift; safe for ensembling."
    else:
        verdict = "SIGNIFICANT SHIFT: Covariate shift detected between train and test."
        
    print(f"  Verdict: {verdict}")
    print(f"Completed in {time.time()-t0:.1f}s.")
    print("=" * 80)

if __name__ == "__main__":
    main()
