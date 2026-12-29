#!/usr/bin/env python3
"""
Pure-Synthetic (Zero External Data) Diverse Inner-10F TE Shallow GBDTs (5-fold):
1. pure_te_lgb4 : LightGBM num_leaves=4 (higher interaction order than leaves=3)
2. pure_te_xgb3 : XGBoost max_depth=3 (higher interaction order than depth=2)

Also tests whether pure synthetic (zero orig rows) beats or complements orig_te_*
AND strengthens our zero-external-data hedge!
Same exact StratifiedKFold(5, shuffle=True, random_state=42), inductive mi_log_freq,
vectorized inner-10-fold heavily smoothed TE (sm=80 on monthly_income, sm=40 otherwise).
"""

import gc
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
from sklearn.model_selection import StratifiedKFold

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
from features import resolve_competition_paths
from train_orig_te_lgb import FLOAT_COLS, CAT_COLS, TE_COLS, add_compact_features, compute_inner_10fold_te

DATA_DIR, OOF_DIR, SUB_DIR, _ = resolve_competition_paths()


def main():
    t0 = time.time()
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    y = (train_df["attrition"] == "Yes").astype(np.int32).values
    raw_cols = [c for c in train_df.columns if c not in ("id", "attrition")]

    X_tr_raw = train_df[raw_cols].copy()
    X_te_raw = test_df[raw_cols].copy()
    del train_df, test_df
    gc.collect()

    for c in CAT_COLS:
        cats = sorted(pd.concat([X_tr_raw[c], X_te_raw[c]]).astype(str).unique())
        X_tr_raw[c] = pd.Categorical(X_tr_raw[c].astype(str), categories=cats)
        X_te_raw[c] = pd.Categorical(X_te_raw[c].astype(str), categories=cats)

    X_tr_base = add_compact_features(X_tr_raw)
    X_te_base = add_compact_features(X_te_raw)
    del X_tr_raw, X_te_raw
    gc.collect()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_lgb = np.zeros(len(y), dtype=np.float32)
    test_lgb = np.zeros(len(X_te_base), dtype=np.float32)
    oof_xgb = np.zeros(len(y), dtype=np.float32)
    test_xgb = np.zeros(len(X_te_base), dtype=np.float32)
    fa_l, fa_x = [], []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_tr_base, y)):
        tf = time.time()
        y_tr, y_va = y[tr_idx], y[va_idx]
        X_tr_f = X_tr_base.iloc[tr_idx].copy().reset_index(drop=True)
        X_va_f = X_tr_base.iloc[va_idx].copy().reset_index(drop=True)
        X_te_f = X_te_base.copy().reset_index(drop=True)

        # Strictly inductive per-fold mi_log_freq
        mi_fmap = X_tr_f["monthly_income"].value_counts()
        X_tr_f["mi_log_freq"] = np.log1p(X_tr_f["monthly_income"].map(mi_fmap).fillna(0)).astype(np.float32)
        X_va_f["mi_log_freq"] = np.log1p(X_va_f["monthly_income"].map(mi_fmap).fillna(0)).astype(np.float32)
        X_te_f["mi_log_freq"] = np.log1p(X_te_f["monthly_income"].map(mi_fmap).fillna(0)).astype(np.float32)

        inner_skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=900 + fold)
        inner_splits = list(inner_skf.split(X_tr_f, y_tr))
        for col in TE_COLS:
            sm = 80.0 if col == "monthly_income" else 40.0
            tr_te, va_te, te_te = compute_inner_10fold_te(
                X_tr_f[col].values, y_tr, X_va_f[col].values, X_te_f[col].values, sm, inner_splits
            )
            X_tr_f[f"{col}_te"] = tr_te
            X_va_f[f"{col}_te"] = va_te
            X_te_f[f"{col}_te"] = te_te

        # 1. LightGBM num_leaves=4 (pure synthetic, zero orig)
        dtr = lgb.Dataset(X_tr_f, label=y_tr, categorical_feature=CAT_COLS, free_raw_data=True)
        dva = lgb.Dataset(X_va_f, label=y_va, categorical_feature=CAT_COLS, reference=dtr, free_raw_data=True)
        tm = time.time()
        bst_l = lgb.train(
            {
                "objective": "binary",
                "metric": "auc",
                "learning_rate": 0.05,
                "num_leaves": 4,
                "min_child_samples": 250,
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.5,
                "reg_alpha": 2.5,
                "reg_lambda": 30.0,
                "cat_smooth": 60.0,
                "min_data_per_group": 500,
                "n_jobs": 8,
                "seed": 342 + fold,
                "verbose": -1,
            },
            dtr,
            num_boost_round=5000,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(150, verbose=False)],
        )
        p_tr_l = bst_l.predict(X_tr_f, num_iteration=bst_l.best_iteration)
        p_va_l = bst_l.predict(X_va_f, num_iteration=bst_l.best_iteration)
        p_te_l = bst_l.predict(X_te_f, num_iteration=bst_l.best_iteration)
        oof_lgb[va_idx] = p_va_l.astype(np.float32)
        test_lgb += (p_te_l / skf.n_splits).astype(np.float32)
        al_tr = roc_auc_score(y_tr, p_tr_l)
        al = roc_auc_score(y_va, p_va_l)
        fa_l.append(al)
        print(f"  [F{fold} pure_te_lgb4] val={al:.6f} tr={al_tr:.6f} gap={al_tr-al:+.4f} it={bst_l.best_iteration} ({time.time()-tm:.1f}s)", flush=True)
        del dtr, dva, bst_l
        gc.collect()

        # 2. XGBoost max_depth=3 (pure synthetic, zero orig)
        for c in CAT_COLS:
            X_tr_f[c] = X_tr_f[c].cat.codes.astype(np.int32)
            X_va_f[c] = X_va_f[c].cat.codes.astype(np.int32)
            X_te_f[c] = X_te_f[c].cat.codes.astype(np.int32)
        xtr = xgb.DMatrix(X_tr_f, label=y_tr)
        xva = xgb.DMatrix(X_va_f, label=y_va)
        xte = xgb.DMatrix(X_te_f)
        tm = time.time()
        bst_x = xgb.train(
            {
                "objective": "binary:logistic",
                "eval_metric": "auc",
                "tree_method": "hist",
                "learning_rate": 0.05,
                "max_depth": 3,
                "min_child_weight": 80.0,
                "subsample": 0.8,
                "colsample_bytree": 0.5,
                "reg_alpha": 2.5,
                "reg_lambda": 40.0,
                "nthread": 8,
                "seed": 442 + fold,
            },
            xtr,
            num_boost_round=5000,
            evals=[(xva, "va")],
            early_stopping_rounds=150,
            verbose_eval=False,
        )
        p_tr_x = bst_x.predict(xtr, iteration_range=(0, bst_x.best_iteration + 1))
        p_va_x = bst_x.predict(xva, iteration_range=(0, bst_x.best_iteration + 1))
        p_te_x = bst_x.predict(xte, iteration_range=(0, bst_x.best_iteration + 1))
        oof_xgb[va_idx] = p_va_x.astype(np.float32)
        test_xgb += (p_te_x / skf.n_splits).astype(np.float32)
        ax_tr = roc_auc_score(y_tr, p_tr_x)
        ax = roc_auc_score(y_va, p_va_x)
        fa_x.append(ax)
        print(f"  [F{fold} pure_te_xgb3] val={ax:.6f} tr={ax_tr:.6f} gap={ax_tr-ax:+.4f} it={bst_x.best_iteration} ({time.time()-tm:.1f}s) | fold={time.time()-tf:.1f}s", flush=True)
        del X_tr_f, X_va_f, X_te_f, xtr, xva, xte, bst_x
        gc.collect()

    for name, o, t, fa in [
        ("pure_te_lgb4", oof_lgb, test_lgb, fa_l),
        ("pure_te_xgb3", oof_xgb, test_xgb, fa_x),
    ]:
        np.save(OOF_DIR / f"oof_{name}.npy", o)
        np.save(OOF_DIR / f"test_{name}.npy", t)
        print(
            f">>> {name:16s} | Pooled AUC={roc_auc_score(y, o):.6f} | "
            f"Mean={np.mean(fa):.6f}±{np.std(fa):.6f} | "
            f"PR={average_precision_score(y, o):.6f} | LL={log_loss(y, o):.6f}",
            flush=True,
        )
    print(f"Total runtime: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
