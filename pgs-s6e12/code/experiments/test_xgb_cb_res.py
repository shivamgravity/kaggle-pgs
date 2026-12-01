#!/usr/bin/env python3
"""
Fold 0 Multi-Paradigm Test (with cached 4-fold inner Spline-GAM init_score):
1. Spline-GAM (n_knots=8, newton-cholesky)
2. Residual LightGBM (leaves=4, leaves=5)
3. Residual XGBoost (max_depth=2, max_depth=3) & Standalone XGBoost (max_depth=4)
4. Residual CatBoost (depth=4) & Standalone CatBoost (depth=5)
5. Multi-Paradigm Fold 0 Ensemble Check
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "dataset"
OOF_DIR = ROOT_DIR / "oof_preds"
OOF_DIR.mkdir(parents=True, exist_ok=True)


def main():
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    y = (train_df["attrition"] == "Yes").astype(np.int32).values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tr_idx, va_idx = next(skf.split(train_df, y))

    raw_cols = [c for c in train_df.columns if c not in ("id", "attrition")]
    raw_num = [c for c in raw_cols if pd.api.types.is_numeric_dtype(train_df[c]) and not pd.api.types.is_bool_dtype(train_df[c])]
    raw_cat = [c for c in raw_cols if c not in raw_num]

    cache_path = OOF_DIR / "fold0_gam_cache.npz"
    if cache_path.exists():
        c = np.load(cache_path)
        init_tr, init_va, va_gam = c["init_tr"], c["init_va"], c["va_gam"]
        print(f"[Spline-GAM (cached)] AUC={roc_auc_score(y[va_idx], va_gam):.6f}", flush=True)
    else:
        t0 = time.time()
        inner_skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=100)
        X_gam_tr = train_df.iloc[tr_idx][raw_cols].copy()
        X_gam_va = train_df.iloc[va_idx][raw_cols].copy()
        for c in raw_cat:
            X_gam_tr[c] = X_gam_tr[c].astype(str)
            X_gam_va[c] = X_gam_va[c].astype(str)

        pre_gam = ColumnTransformer([
            ("spline", SplineTransformer(n_knots=8, degree=3, include_bias=False), raw_num),
            ("cat", OneHotEncoder(handle_unknown="ignore"), raw_cat),
        ])
        inner_oof = np.zeros(len(tr_idx), dtype=np.float64)
        va_gam = np.zeros(len(va_idx), dtype=np.float64)
        for in_tr, in_va in inner_skf.split(X_gam_tr, y[tr_idx]):
            pipe = Pipeline([("pre", pre_gam), ("clf", LogisticRegression(C=0.5, max_iter=100, solver="newton-cholesky"))])
            pipe.fit(X_gam_tr.iloc[in_tr], y[tr_idx][in_tr])
            inner_oof[in_va] = pipe.predict_proba(X_gam_tr.iloc[in_va])[:, 1]
            va_gam += pipe.predict_proba(X_gam_va)[:, 1] / 4.0

        init_tr = logit(np.clip(inner_oof, 1e-5, 1.0 - 1e-5))
        init_va = logit(np.clip(va_gam, 1e-5, 1.0 - 1e-5))
        np.savez(cache_path, init_tr=init_tr, init_va=init_va, va_gam=va_gam)
        print(f"[Spline-GAM] AUC={roc_auc_score(y[va_idx], va_gam):.6f} ({time.time()-t0:.1f}s)", flush=True)

    X_tr_c = train_df.iloc[tr_idx][raw_cols].copy()
    X_va_c = train_df.iloc[va_idx][raw_cols].copy()
    for c in raw_cat:
        cats = sorted(X_tr_c[c].astype(str).unique())
        X_tr_c[c] = pd.Categorical(X_tr_c[c].astype(str), categories=cats)
        X_va_c[c] = pd.Categorical(X_va_c[c].astype(str), categories=cats)

    # Residual LightGBM leaves=4
    t0 = time.time()
    lgb_res4 = lgb.LGBMClassifier(
        n_estimators=7000, learning_rate=0.05, num_leaves=4, min_child_samples=150,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
        reg_alpha=3.0, reg_lambda=15.0, cat_smooth=50.0, min_data_per_group=500,
        random_state=42, n_jobs=-1, verbose=-1
    )
    lgb_res4.fit(
        X_tr_c, y[tr_idx], init_score=init_tr,
        eval_set=[(X_va_c, y[va_idx])], eval_init_score=[init_va],
        eval_metric="auc", callbacks=[lgb.early_stopping(150, verbose=False)]
    )
    p_lgb_res4 = 1.0 / (1.0 + np.exp(-(lgb_res4.predict(X_va_c, raw_score=True) + init_va)))
    print(f"[LGBM Res leaves=4] AUC={roc_auc_score(y[va_idx], p_lgb_res4):.6f} | iter={lgb_res4.best_iteration_} ({time.time()-t0:.1f}s)", flush=True)

    # Residual XGBoost depth=2
    t0 = time.time()
    xgb_res2 = xgb.XGBClassifier(
        n_estimators=6000, learning_rate=0.05, max_depth=2, min_child_weight=100,
        subsample=0.8, colsample_bytree=0.6, reg_alpha=3.0, reg_lambda=15.0,
        tree_method="hist", enable_categorical=True, max_cat_to_onehot=4,
        eval_metric="auc", early_stopping_rounds=150, random_state=42, n_jobs=-1
    )
    xgb_res2.fit(
        X_tr_c, y[tr_idx], base_margin=init_tr,
        eval_set=[(X_va_c, y[va_idx])], base_margin_eval_set=[init_va], verbose=False
    )
    p_xgb_res2 = xgb_res2.predict_proba(X_va_c, base_margin=init_va)[:, 1]
    print(f"[XGB Res depth=2]   AUC={roc_auc_score(y[va_idx], p_xgb_res2):.6f} | iter={xgb_res2.best_iteration} ({time.time()-t0:.1f}s)", flush=True)

    # Residual XGBoost depth=3
    t0 = time.time()
    xgb_res3 = xgb.XGBClassifier(
        n_estimators=5000, learning_rate=0.04, max_depth=3, min_child_weight=100,
        subsample=0.8, colsample_bytree=0.6, reg_alpha=3.0, reg_lambda=15.0,
        tree_method="hist", enable_categorical=True, max_cat_to_onehot=4,
        eval_metric="auc", early_stopping_rounds=150, random_state=142, n_jobs=-1
    )
    xgb_res3.fit(
        X_tr_c, y[tr_idx], base_margin=init_tr,
        eval_set=[(X_va_c, y[va_idx])], base_margin_eval_set=[init_va], verbose=False
    )
    p_xgb_res3 = xgb_res3.predict_proba(X_va_c, base_margin=init_va)[:, 1]
    print(f"[XGB Res depth=3]   AUC={roc_auc_score(y[va_idx], p_xgb_res3):.6f} | iter={xgb_res3.best_iteration} ({time.time()-t0:.1f}s)", flush=True)

    # Residual CatBoost depth=4
    t0 = time.time()
    X_tr_cb = train_df.iloc[tr_idx][raw_cols].copy()
    X_va_cb = train_df.iloc[va_idx][raw_cols].copy()
    for c in raw_cat:
        X_tr_cb[c] = X_tr_cb[c].astype(str)
        X_va_cb[c] = X_va_cb[c].astype(str)
    tr_pool = Pool(X_tr_cb, y[tr_idx], cat_features=raw_cat, baseline=init_tr)
    va_pool = Pool(X_va_cb, y[va_idx], cat_features=raw_cat, baseline=init_va)
    cb_res4 = CatBoostClassifier(
        iterations=4000, learning_rate=0.06, depth=4, l2_leaf_reg=20.0,
        eval_metric="AUC", early_stopping_rounds=150, random_seed=42, thread_count=-1, verbose=False
    )
    cb_res4.fit(tr_pool, eval_set=va_pool, use_best_model=True)
    p_cb_res4 = cb_res4.predict_proba(va_pool)[:, 1]
    print(f"[CB Res depth=4]    AUC={roc_auc_score(y[va_idx], p_cb_res4):.6f} | iter={cb_res4.get_best_iteration()} ({time.time()-t0:.1f}s)", flush=True)

    # Multi-paradigm Fold 0 logit blend
    l_lgb = logit(np.clip(p_lgb_res4, 1e-6, 1 - 1e-6))
    l_xgb2 = logit(np.clip(p_xgb_res2, 1e-6, 1 - 1e-6))
    l_xgb3 = logit(np.clip(p_xgb_res3, 1e-6, 1 - 1e-6))
    l_cb4 = logit(np.clip(p_cb_res4, 1e-6, 1 - 1e-6))

    eq3 = (l_lgb + l_xgb2 + l_cb4) / 3.0
    eq4 = (l_lgb + l_xgb2 + l_xgb3 + l_cb4) / 4.0
    print(f"\nFold 0 Equal Logit Blend (LGB4 + XGB2 + CB4)       : {roc_auc_score(y[va_idx], eq3):.6f}")
    print(f"Fold 0 Equal Logit Blend (LGB4 + XGB2 + XGB3 + CB4): {roc_auc_score(y[va_idx], eq4):.6f}")


if __name__ == "__main__":
    main()
