#!/usr/bin/env python3
"""
Stage 2: 5-Fold Residual & Regularized GBDT Suite for S6E12.

Consumes the 100% leak-free nested Spline-GAM margins from Stage 1
(oof_preds/nested_init_fold{k}.npz) and trains:
1. Residual LightGBM (num_leaves=4, cat_smooth=50)
2. Residual XGBoost (max_depth=3, hist)
3. Residual XGBoost (max_depth=2, hist)
4. Standalone Regularized LightGBM (num_leaves=7, cat_smooth=50)

Saves all OOF and test predictions to oof_preds/ immediately after each model completes.
"""

import gc
import sys
from pathlib import Path
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
from sklearn.model_selection import StratifiedKFold

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
from features import resolve_competition_paths

DATA_DIR, OOF_DIR, SUB_DIR, IS_KAGGLE = resolve_competition_paths()
OOF_DIR.mkdir(parents=True, exist_ok=True)


def run_res_lgb(X_df, X_test_df, y, skf, init_folds, num_leaves=4, lr=0.05, tag="res_lgb4"):
    t0 = time.time()
    oof = np.zeros(len(X_df), dtype=np.float64)
    test_pred = np.zeros(len(X_test_df), dtype=np.float64)
    fold_aucs = []
    iters = []

    print(f"\n--- Training {tag} (num_leaves={num_leaves}, lr={lr}) ---", flush=True)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_df, y)):
        init_tr, init_va, init_te = init_folds[fold]
        model = lgb.LGBMClassifier(
            n_estimators=7000,
            learning_rate=lr,
            num_leaves=num_leaves,
            min_child_samples=150,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.6,
            reg_alpha=3.0,
            reg_lambda=15.0,
            cat_smooth=50.0,
            min_data_per_group=500,
            random_state=42 + fold,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            X_df.iloc[tr_idx],
            y[tr_idx],
            init_score=init_tr,
            eval_set=[(X_df.iloc[va_idx], y[va_idx])],
            eval_init_score=[init_va],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(150, verbose=False)],
        )
        va_p = 1.0 / (1.0 + np.exp(-(model.predict(X_df.iloc[va_idx], raw_score=True) + init_va)))
        te_p = 1.0 / (1.0 + np.exp(-(model.predict(X_test_df, raw_score=True) + init_te)))
        oof[va_idx] = va_p
        test_pred += te_p / skf.n_splits
        f_auc = roc_auc_score(y[va_idx], va_p)
        fold_aucs.append(f_auc)
        iters.append(model.best_iteration_)
        print(f"  [{tag} Fold {fold}] AUC={f_auc:.6f} | iter={model.best_iteration_}", flush=True)

    pooled_auc = roc_auc_score(y, oof)
    pr_auc = average_precision_score(y, oof)
    ll = log_loss(y, oof)
    np.save(OOF_DIR / f"oof_{tag}.npy", oof)
    np.save(OOF_DIR / f"test_{tag}.npy", test_pred)
    print(
        f"[{tag}] Pooled AUC={pooled_auc:.6f} | Mean={np.mean(fold_aucs):.6f} +/- {np.std(fold_aucs):.6f} "
        f"| PR={pr_auc:.6f} | LogLoss={ll:.6f} | AvgIter={np.mean(iters):.0f} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return oof, test_pred


def run_res_xgb(X_df, X_test_df, y, skf, init_folds, max_depth=3, lr=0.04, seed_offset=0, tag="res_xgb3"):
    t0 = time.time()
    oof = np.zeros(len(X_df), dtype=np.float64)
    test_pred = np.zeros(len(X_test_df), dtype=np.float64)
    fold_aucs = []
    iters = []

    print(f"\n--- Training {tag} (max_depth={max_depth}, lr={lr}) ---", flush=True)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_df, y)):
        init_tr, init_va, init_te = init_folds[fold]
        model = xgb.XGBClassifier(
            n_estimators=6000,
            learning_rate=lr,
            max_depth=max_depth,
            min_child_weight=100,
            subsample=0.8,
            colsample_bytree=0.6,
            reg_alpha=3.0,
            reg_lambda=15.0,
            tree_method="hist",
            enable_categorical=True,
            max_cat_to_onehot=4,
            eval_metric="auc",
            early_stopping_rounds=150,
            random_state=42 + seed_offset + fold,
            n_jobs=-1,
        )
        model.fit(
            X_df.iloc[tr_idx],
            y[tr_idx],
            base_margin=init_tr,
            eval_set=[(X_df.iloc[va_idx], y[va_idx])],
            base_margin_eval_set=[init_va],
            verbose=False,
        )
        va_p = model.predict_proba(X_df.iloc[va_idx], base_margin=init_va)[:, 1]
        te_p = model.predict_proba(X_test_df, base_margin=init_te)[:, 1]
        oof[va_idx] = va_p
        test_pred += te_p / skf.n_splits
        f_auc = roc_auc_score(y[va_idx], va_p)
        fold_aucs.append(f_auc)
        iters.append(model.best_iteration)
        print(f"  [{tag} Fold {fold}] AUC={f_auc:.6f} | iter={model.best_iteration}", flush=True)

    pooled_auc = roc_auc_score(y, oof)
    pr_auc = average_precision_score(y, oof)
    ll = log_loss(y, oof)
    np.save(OOF_DIR / f"oof_{tag}.npy", oof)
    np.save(OOF_DIR / f"test_{tag}.npy", test_pred)
    print(
        f"[{tag}] Pooled AUC={pooled_auc:.6f} | Mean={np.mean(fold_aucs):.6f} +/- {np.std(fold_aucs):.6f} "
        f"| PR={pr_auc:.6f} | LogLoss={ll:.6f} | AvgIter={np.mean(iters):.0f} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return oof, test_pred


def run_std_lgb(X_df, X_test_df, y, skf, num_leaves=7, lr=0.05, tag="std_lgb7"):
    t0 = time.time()
    oof = np.zeros(len(X_df), dtype=np.float64)
    test_pred = np.zeros(len(X_test_df), dtype=np.float64)
    fold_aucs = []
    iters = []

    print(f"\n--- Training {tag} (standalone num_leaves={num_leaves}, lr={lr}) ---", flush=True)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_df, y)):
        model = lgb.LGBMClassifier(
            n_estimators=6000,
            learning_rate=lr,
            num_leaves=num_leaves,
            min_child_samples=120,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=2.0,
            reg_lambda=10.0,
            cat_smooth=50.0,
            min_data_per_group=500,
            random_state=142 + fold,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            X_df.iloc[tr_idx],
            y[tr_idx],
            eval_set=[(X_df.iloc[va_idx], y[va_idx])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(150, verbose=False)],
        )
        va_p = model.predict_proba(X_df.iloc[va_idx])[:, 1]
        te_p = model.predict_proba(X_test_df)[:, 1]
        oof[va_idx] = va_p
        test_pred += te_p / skf.n_splits
        f_auc = roc_auc_score(y[va_idx], va_p)
        fold_aucs.append(f_auc)
        iters.append(model.best_iteration_)
        print(f"  [{tag} Fold {fold}] AUC={f_auc:.6f} | iter={model.best_iteration_}", flush=True)

    pooled_auc = roc_auc_score(y, oof)
    pr_auc = average_precision_score(y, oof)
    ll = log_loss(y, oof)
    np.save(OOF_DIR / f"oof_{tag}.npy", oof)
    np.save(OOF_DIR / f"test_{tag}.npy", test_pred)
    print(
        f"[{tag}] Pooled AUC={pooled_auc:.6f} | Mean={np.mean(fold_aucs):.6f} +/- {np.std(fold_aucs):.6f} "
        f"| PR={pr_auc:.6f} | LogLoss={ll:.6f} | AvgIter={np.mean(iters):.0f} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return oof, test_pred


def main():
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    y = (train_df["attrition"] == "Yes").astype(np.int32).values

    feat_cols = [c for c in test_df.columns if c != "id"]
    num_cols = [c for c in feat_cols if pd.api.types.is_numeric_dtype(train_df[c]) and not pd.api.types.is_bool_dtype(train_df[c])]
    cat_cols = [c for c in feat_cols if c not in num_cols]

    X_df = train_df[feat_cols].copy()
    X_test_df = test_df[feat_cols].copy()
    for c in cat_cols:
        cats = sorted(X_df[c].astype(str).unique())
        X_df[c] = pd.Categorical(X_df[c].astype(str), categories=cats)
        X_test_df[c] = pd.Categorical(X_test_df[c].astype(str), categories=cats)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    init_folds = {}
    for fold in range(5):
        npz = np.load(OOF_DIR / f"nested_init_fold{fold}.npz")
        init_folds[fold] = (npz["init_tr"], npz["init_va"], npz["init_te"])

    print("=" * 80)
    print("STAGE 2: 5-FOLD RESIDUAL & REGULARIZED GBDT SUITE")
    print("=" * 80)

    run_res_lgb(X_df, X_test_df, y, skf, init_folds, num_leaves=4, lr=0.05, tag="res_lgb4")
    gc.collect()
    run_res_xgb(X_df, X_test_df, y, skf, init_folds, max_depth=3, lr=0.04, seed_offset=0, tag="res_xgb3")
    gc.collect()
    run_res_xgb(X_df, X_test_df, y, skf, init_folds, max_depth=2, lr=0.05, seed_offset=100, tag="res_xgb2")
    gc.collect()
    run_std_lgb(X_df, X_test_df, y, skf, num_leaves=7, lr=0.05, tag="std_lgb7")
    gc.collect()


if __name__ == "__main__":
    main()
