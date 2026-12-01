#!/usr/bin/env python3
"""
Fast Fold 0 check using cached fold0_gam_cache.npz:
1. max_bin=512 and max_bin=1024 on Residual XGBoost (depth=2) and Residual LGBM (leaves=4)
2. Appending original 5,000-row dataset (employee_attrition_hr_2026.csv) to Fold 0 training set
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "dataset"
OOF_DIR = ROOT_DIR / "oof_preds"


def main():
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    y = (train_df["attrition"] == "Yes").astype(np.int32).values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tr_idx, va_idx = next(skf.split(train_df, y))

    raw_cols = [c for c in train_df.columns if c not in ("id", "attrition")]
    raw_num = [c for c in raw_cols if pd.api.types.is_numeric_dtype(train_df[c]) and not pd.api.types.is_bool_dtype(train_df[c])]
    raw_cat = [c for c in raw_cols if c not in raw_num]

    c = np.load(OOF_DIR / "fold0_gam_cache.npz")
    init_tr, init_va = c["init_tr"], c["init_va"]

    X_tr_c = train_df.iloc[tr_idx][raw_cols].copy()
    X_va_c = train_df.iloc[va_idx][raw_cols].copy()
    for col in raw_cat:
        cats = sorted(X_tr_c[col].astype(str).unique())
        X_tr_c[col] = pd.Categorical(X_tr_c[col].astype(str), categories=cats)
        X_va_c[col] = pd.Categorical(X_va_c[col].astype(str), categories=cats)

    # 1. max_bin=512 on Res LGBM leaves=4
    for mb in [512, 1024]:
        t0 = time.time()
        m = lgb.LGBMClassifier(
            n_estimators=7000, learning_rate=0.05, num_leaves=4, min_child_samples=150,
            max_bin=mb, subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
            reg_alpha=3.0, reg_lambda=15.0, cat_smooth=50.0, min_data_per_group=500,
            random_state=42, n_jobs=-1, verbose=-1
        )
        m.fit(
            X_tr_c, y[tr_idx], init_score=init_tr,
            eval_set=[(X_va_c, y[va_idx])], eval_init_score=[init_va],
            eval_metric="auc", callbacks=[lgb.early_stopping(150, verbose=False)]
        )
        p = 1.0 / (1.0 + np.exp(-(m.predict(X_va_c, raw_score=True) + init_va)))
        print(f"[Res LGBM4 max_bin={mb:4d}] Fold0 AUC={roc_auc_score(y[va_idx], p):.6f} | iter={m.best_iteration_} ({time.time()-t0:.1f}s)", flush=True)

    # 2. max_bin=512 on Res XGB depth=2
    t0 = time.time()
    xm = xgb.XGBClassifier(
        n_estimators=6000, learning_rate=0.05, max_depth=2, min_child_weight=100,
        max_bin=512, subsample=0.8, colsample_bytree=0.6, reg_alpha=3.0, reg_lambda=15.0,
        tree_method="hist", enable_categorical=True, max_cat_to_onehot=4,
        eval_metric="auc", early_stopping_rounds=150, random_state=42, n_jobs=-1
    )
    xm.fit(
        X_tr_c, y[tr_idx], base_margin=init_tr,
        eval_set=[(X_va_c, y[va_idx])], base_margin_eval_set=[init_va], verbose=False
    )
    px = xm.predict_proba(X_va_c, base_margin=init_va)[:, 1]
    print(f"[Res XGB2  max_bin= 512] Fold0 AUC={roc_auc_score(y[va_idx], px):.6f} | iter={xm.best_iteration} ({time.time()-t0:.1f}s)", flush=True)

    # 3. Standalone LGBM leaves=7 with vs without Orig 5k rows
    orig_df = pd.read_csv(DATA_DIR / "orig/employee_attrition_hr_2026.csv")
    orig_y = (orig_df["attrition"] == "Yes").astype(np.int32).values
    X_orig = orig_df[raw_cols].copy()
    for col in raw_cat:
        cats = sorted(X_tr_c[col].astype(str).unique())
        X_orig[col] = pd.Categorical(X_orig[col].astype(str), categories=cats)

    for label, X_fit, y_fit in [
        ("Std LGBM7 (No Orig)", X_tr_c, y[tr_idx]),
        ("Std LGBM7 (+5k Orig)", pd.concat([X_tr_c, X_orig], ignore_index=True), np.concatenate([y[tr_idx], orig_y])),
    ]:
        t0 = time.time()
        sm = lgb.LGBMClassifier(
            n_estimators=5000, learning_rate=0.05, num_leaves=7, min_child_samples=120,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            reg_alpha=2.0, reg_lambda=10.0, cat_smooth=50.0, min_data_per_group=500,
            random_state=142, n_jobs=-1, verbose=-1
        )
        sm.fit(X_fit, y_fit, eval_set=[(X_va_c, y[va_idx])], eval_metric="auc", callbacks=[lgb.early_stopping(150, verbose=False)])
        sp = sm.predict_proba(X_va_c)[:, 1]
        print(f"[{label:22s}] Fold0 AUC={roc_auc_score(y[va_idx], sp):.6f} | iter={sm.best_iteration_} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
