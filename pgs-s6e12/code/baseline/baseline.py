#!/usr/bin/env python3
"""
Leak-Free 5-Fold Stratified Baseline for Playground Series S6E12
(Predicting Employee Attrition).

Runs:
1. Logistic Regression baseline (StandardScaler + OneHotEncoder inside each fold)
2. LightGBM baseline (native categorical support, early stopping inside each fold)

Saves strictly out-of-fold predictions to oof_preds/ and a verified test
submission to submission/baseline_lgb_submission.csv.
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def resolve_paths():
    """Detect Kaggle server vs. local workspace paths."""
    kaggle_inputs = [
        Path("/kaggle/input/playground-series-s6e12"),
        Path("/kaggle/input/competitions/playground-series-s6e12"),
    ]
    for candidate in kaggle_inputs:
        if (candidate / "train.csv").exists():
            work_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
            return candidate, work_dir / "oof_preds", work_dir, True

    root_dir = Path(__file__).resolve().parents[2]
    return root_dir / "dataset", root_dir / "oof_preds", root_dir / "submission", False


DATA_DIR, OOF_DIR, SUB_DIR, IS_KAGGLE = resolve_paths()
OOF_DIR.mkdir(parents=True, exist_ok=True)
SUB_DIR.mkdir(parents=True, exist_ok=True)


def run_lr_baseline(train_df, test_df, y, num_cols, cat_cols, skf):
    """5-fold Logistic Regression with fold-local scaling and one-hot encoding."""
    t0 = time.time()
    oof = np.zeros(len(train_df), dtype=np.float64)
    test_pred = np.zeros(len(test_df), dtype=np.float64)

    X = train_df[num_cols + cat_cols].copy()
    X_test = test_df[num_cols + cat_cols].copy()
    for c in cat_cols:
        X[c] = X[c].astype(str)
        X_test[c] = X_test[c].astype(str)

    fold_aucs = []
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        pre = ColumnTransformer([
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), cat_cols),
        ])
        pipe = Pipeline([
            ("pre", pre),
            ("clf", LogisticRegression(C=1.0, max_iter=500, solver="lbfgs")),
        ])
        pipe.fit(X.iloc[tr_idx], y[tr_idx])
        va_p = pipe.predict_proba(X.iloc[va_idx])[:, 1]
        oof[va_idx] = va_p
        test_pred += pipe.predict_proba(X_test)[:, 1] / skf.n_splits
        f_auc = roc_auc_score(y[va_idx], va_p)
        fold_aucs.append(f_auc)

    pooled_auc = roc_auc_score(y, oof)
    pr_auc = average_precision_score(y, oof)
    ll = log_loss(y, oof)
    print(
        f"[LogisticRegression] Pooled AUC={pooled_auc:.6f} | Mean Fold={np.mean(fold_aucs):.6f} "
        f"+/- {np.std(fold_aucs):.6f} | PR-AUC={pr_auc:.6f} | LogLoss={ll:.6f} ({time.time()-t0:.1f}s)"
    )
    return oof, test_pred, pooled_auc, pr_auc, ll


def run_lgb_baseline(train_df, test_df, y, num_cols, cat_cols, skf):
    """5-fold LightGBM baseline with native categorical splits and early stopping."""
    t0 = time.time()
    oof = np.zeros(len(train_df), dtype=np.float64)
    test_pred = np.zeros(len(test_df), dtype=np.float64)

    X = train_df[num_cols + cat_cols].copy()
    X_test = test_df[num_cols + cat_cols].copy()
    for c in cat_cols:
        cats = sorted(X[c].astype(str).unique())
        X[c] = pd.Categorical(X[c].astype(str), categories=cats)
        X_test[c] = pd.Categorical(X_test[c].astype(str), categories=cats)

    fold_aucs = []
    best_iters = []
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        model = lgb.LGBMClassifier(
            n_estimators=4000,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=42 + fold,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            X.iloc[tr_idx],
            y[tr_idx],
            eval_set=[(X.iloc[va_idx], y[va_idx])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        va_p = model.predict_proba(X.iloc[va_idx])[:, 1]
        oof[va_idx] = va_p
        test_pred += model.predict_proba(X_test)[:, 1] / skf.n_splits
        f_auc = roc_auc_score(y[va_idx], va_p)
        fold_aucs.append(f_auc)
        best_iters.append(model.best_iteration_)
        print(f"  [LGBM Fold {fold}] AUC={f_auc:.6f} | best_iter={model.best_iteration_}", flush=True)

    pooled_auc = roc_auc_score(y, oof)
    pr_auc = average_precision_score(y, oof)
    ll = log_loss(y, oof)
    print(
        f"[LightGBM Baseline ] Pooled AUC={pooled_auc:.6f} | Mean Fold={np.mean(fold_aucs):.6f} "
        f"+/- {np.std(fold_aucs):.6f} | PR-AUC={pr_auc:.6f} | LogLoss={ll:.6f} | "
        f"AvgIter={np.mean(best_iters):.0f} ({time.time()-t0:.1f}s)"
    )

    # Top feature importances from last fold
    imp = pd.Series(model.feature_importances_, index=num_cols + cat_cols).sort_values(ascending=False)
    print("\nTop 15 LightGBM Split Importances (Fold 4):")
    for feat, val in imp.head(15).items():
        print(f"  {feat:30s}: {int(val)}")

    return oof, test_pred, pooled_auc, pr_auc, ll


def main():
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    sub_sample = pd.read_csv(DATA_DIR / "sample_submission.csv")

    y = (train_df["attrition"] == "Yes").astype(np.int32).values
    feat_cols = [c for c in test_df.columns if c != "id"]
    num_cols = [c for c in feat_cols if pd.api.types.is_numeric_dtype(train_df[c]) and not pd.api.types.is_bool_dtype(train_df[c])]
    cat_cols = [c for c in feat_cols if c not in num_cols]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("=" * 80)
    print("PGS-S6E12: LEAK-FREE 5-FOLD STRATIFIED BASELINES")
    print(f"Environment: {'Kaggle Server' if IS_KAGGLE else 'Local Workspace'}")
    print(f"DATA_DIR: {DATA_DIR}")
    print(f"OOF_DIR : {OOF_DIR}")
    print(f"SUB_DIR : {SUB_DIR}")
    print("=" * 80)

    oof_lr, test_lr, auc_lr, _, _ = run_lr_baseline(train_df, test_df, y, num_cols, cat_cols, skf)
    np.save(OOF_DIR / "oof_baseline_lr.npy", oof_lr)
    np.save(OOF_DIR / "test_baseline_lr.npy", test_lr)

    oof_lgb, test_lgb, auc_lgb, _, _ = run_lgb_baseline(train_df, test_df, y, num_cols, cat_cols, skf)
    np.save(OOF_DIR / "oof_baseline_lgb.npy", oof_lgb)
    np.save(OOF_DIR / "test_baseline_lgb.npy", test_lgb)

    # Check quick 50/50 or 95/5 sanity blend on OOF
    for w_lr in [0.05, 0.10, 0.15]:
        blend_auc = roc_auc_score(y, (1.0 - w_lr) * oof_lgb + w_lr * oof_lr)
        print(f"Sanity Blend ({1-w_lr:.2f} LGB + {w_lr:.2f} LR) OOF AUC: {blend_auc:.6f}")

    # Save verified LightGBM baseline submission
    sub = pd.DataFrame({"id": test_df["id"].values, "attrition": np.clip(test_lgb, 1e-6, 1.0 - 1e-6)})
    assert len(sub) == len(sub_sample), "Submission length mismatch!"
    assert (sub["id"].values == sub_sample["id"].values).all(), "Submission ID mismatch!"
    assert not sub["attrition"].isna().any(), "NaNs in submission!"
    out_path = SUB_DIR / "baseline_lgb_submission.csv"
    sub.to_csv(out_path, index=False)
    print(f"\nSaved verified submission: {out_path} ({len(sub):,} rows, mean pred={sub['attrition'].mean():.6f})")
    if IS_KAGGLE:
        kaggle_sub_path = SUB_DIR / "submission.csv"
        sub.to_csv(kaggle_sub_path, index=False)
        print(f"Saved Kaggle default submission: {kaggle_sub_path}")


if __name__ == "__main__":
    main()
