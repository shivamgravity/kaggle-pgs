#!/usr/bin/env python3
"""
Stage 1: 100% Leak-Free 5-Fold Sparse Spline-GAM (with 3-fold inner nested OOF margins).

Uses sparse_output=True on SplineTransformer & OneHotEncoder to keep RAM usage minimal
while delivering exact cubic B-spline + categorical log-odds margins.

Produces:
- oof_preds/oof_spline_gam.npy       (5-fold outer OOF probabilities)
- oof_preds/test_spline_gam.npy      (5-fold averaged test probabilities)
- oof_preds/nested_init_fold{k}.npz  (strictly leak-free logit init_tr, init_va, init_te per fold)
"""

import gc
import sys
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
from features import resolve_competition_paths

DATA_DIR, OOF_DIR, SUB_DIR, IS_KAGGLE = resolve_competition_paths()
OOF_DIR.mkdir(parents=True, exist_ok=True)


def make_gam_pipeline(num_cols, cat_cols, n_knots=8, c_reg=0.5):
    pre = ColumnTransformer(
        [
            ("spline", SplineTransformer(n_knots=n_knots, degree=3, include_bias=False, sparse_output=True), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), cat_cols),
        ],
        sparse_threshold=1.0,
    )
    return Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(C=c_reg, max_iter=100, solver="newton-cholesky")),
    ])


def main():
    t_start = time.time()
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    y = (train_df["attrition"] == "Yes").astype(np.int32).values

    feat_cols = [c for c in test_df.columns if c != "id"]
    num_cols = [c for c in feat_cols if pd.api.types.is_numeric_dtype(train_df[c]) and not pd.api.types.is_bool_dtype(train_df[c])]
    cat_cols = [c for c in feat_cols if c not in num_cols]

    X = train_df[feat_cols].copy()
    X_test = test_df[feat_cols].copy()
    del train_df, test_df
    gc.collect()

    for c in num_cols:
        X[c] = X[c].astype(np.float32)
        X_test[c] = X_test[c].astype(np.float32)
    for c in cat_cols:
        X[c] = X[c].astype(str)
        X_test[c] = X_test[c].astype(str)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_gam = np.zeros(len(X), dtype=np.float64)
    test_gam = np.zeros(len(X_test), dtype=np.float64)
    fold_aucs = []

    print("=" * 80, flush=True)
    print("STAGE 1: 5-FOLD NESTED SPARSE SPLINE-GAM (n_knots=8, newton-cholesky)", flush=True)
    print("=" * 80, flush=True)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        tf = time.time()
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va, y_va = X.iloc[va_idx], y[va_idx]

        # Inner 3-fold OOF strictly inside tr_idx -> zero leakage into va_idx
        inner_skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=100 + fold)
        inner_oof = np.zeros(len(tr_idx), dtype=np.float64)
        for in_tr, in_va in inner_skf.split(X_tr, y_tr):
            in_pipe = make_gam_pipeline(num_cols, cat_cols)
            in_pipe.fit(X_tr.iloc[in_tr], y_tr[in_tr])
            inner_oof[in_va] = in_pipe.predict_proba(X_tr.iloc[in_va])[:, 1]
            del in_pipe
            gc.collect()

        # Outer fit on full tr_idx -> predict va_idx and test
        outer_pipe = make_gam_pipeline(num_cols, cat_cols)
        outer_pipe.fit(X_tr, y_tr)
        va_p = outer_pipe.predict_proba(X_va)[:, 1]
        te_p = outer_pipe.predict_proba(X_test)[:, 1]
        del outer_pipe
        gc.collect()

        oof_gam[va_idx] = va_p
        test_gam += te_p / skf.n_splits

        init_tr = logit(np.clip(inner_oof, 1e-5, 1.0 - 1e-5)).astype(np.float32)
        init_va = logit(np.clip(va_p, 1e-5, 1.0 - 1e-5)).astype(np.float32)
        init_te = logit(np.clip(te_p, 1e-5, 1.0 - 1e-5)).astype(np.float32)
        np.savez(OOF_DIR / f"nested_init_fold{fold}.npz", init_tr=init_tr, init_va=init_va, init_te=init_te)

        f_auc = roc_auc_score(y_va, va_p)
        fold_aucs.append(f_auc)
        print(f"  [Fold {fold}] Outer AUC={f_auc:.6f} | Inner OOF AUC={roc_auc_score(y_tr, inner_oof):.6f} ({time.time()-tf:.1f}s)", flush=True)

    pooled_auc = roc_auc_score(y, oof_gam)
    pr_auc = average_precision_score(y, oof_gam)
    ll = log_loss(y, oof_gam)
    np.save(OOF_DIR / "oof_spline_gam.npy", oof_gam)
    np.save(OOF_DIR / "test_spline_gam.npy", test_gam)

    print(
        f"\n[Spline-GAM 5-Fold] Pooled AUC={pooled_auc:.6f} | Mean Fold={np.mean(fold_aucs):.6f} "
        f"+/- {np.std(fold_aucs):.6f} | PR-AUC={pr_auc:.6f} | LogLoss={ll:.6f} | Total={time.time()-t_start:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
