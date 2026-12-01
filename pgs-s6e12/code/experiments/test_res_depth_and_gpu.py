#!/usr/bin/env python3
"""
Fast Fold 0 check (using cached fold0_gam_cache.npz):
1. LGBM Res leaves=3 (pure 2-way interactions) & leaves=4 (colsample=0.5)
2. XGBoost GPU speed & AUC test (device="cuda")
3. Spline-GAM + pairwise interactions of top attrition drivers
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, SplineTransformer, StandardScaler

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
    init_tr, init_va, va_gam = c["init_tr"], c["init_va"], c["va_gam"]

    X_tr_c = train_df.iloc[tr_idx][raw_cols].copy()
    X_va_c = train_df.iloc[va_idx][raw_cols].copy()
    for col in raw_cat:
        cats = sorted(X_tr_c[col].astype(str).unique())
        X_tr_c[col] = pd.Categorical(X_tr_c[col].astype(str), categories=cats)
        X_va_c[col] = pd.Categorical(X_va_c[col].astype(str), categories=cats)

    # 1. LGBM Res leaves=3 (colsample=0.6)
    for nl, cs in [(3, 0.6), (4, 0.5)]:
        t0 = time.time()
        m = lgb.LGBMClassifier(
            n_estimators=9000, learning_rate=0.05, num_leaves=nl, min_child_samples=150,
            subsample=0.8, subsample_freq=1, colsample_bytree=cs,
            reg_alpha=3.0, reg_lambda=15.0, cat_smooth=50.0, min_data_per_group=500,
            random_state=42, n_jobs=-1, verbose=-1
        )
        m.fit(
            X_tr_c, y[tr_idx], init_score=init_tr,
            eval_set=[(X_va_c, y[va_idx])], eval_init_score=[init_va],
            eval_metric="auc", callbacks=[lgb.early_stopping(150, verbose=False)]
        )
        p = 1.0 / (1.0 + np.exp(-(m.predict(X_va_c, raw_score=True) + init_va)))
        print(f"[LGBM Res nl={nl}, cs={cs}] AUC={roc_auc_score(y[va_idx], p):.6f} | iter={m.best_iteration_} ({time.time()-t0:.1f}s)", flush=True)

    # 2. XGBoost GPU speed & AUC test
    try:
        t0 = time.time()
        xm = xgb.XGBClassifier(
            n_estimators=6000, learning_rate=0.05, max_depth=2, min_child_weight=100,
            subsample=0.8, colsample_bytree=0.5, reg_alpha=3.0, reg_lambda=15.0,
            tree_method="hist", device="cuda", enable_categorical=True, max_cat_to_onehot=4,
            eval_metric="auc", early_stopping_rounds=150, random_state=42
        )
        xm.fit(
            X_tr_c, y[tr_idx], base_margin=init_tr,
            eval_set=[(X_va_c, y[va_idx])], base_margin_eval_set=[init_va], verbose=False
        )
        px = xm.predict_proba(X_va_c, base_margin=init_va)[:, 1]
        print(f"[XGB GPU d=2, cs=0.5]  AUC={roc_auc_score(y[va_idx], px):.6f} | iter={xm.best_iteration} ({time.time()-t0:.1f}s)", flush=True)
    except Exception as e:
        print(f"[XGB GPU failed]: {e}", flush=True)

    # 3. Spline-GAM + pairwise interactions of top 8 drivers on Fold 0
    t0 = time.time()
    top_int = [
        "burnout_score", "engagement_score", "manager_support_score",
        "work_life_balance_score", "overtime_hours_per_week", "salary_hike_pct",
        "years_since_promotion", "commute_minutes"
    ]
    X_g_tr = train_df.iloc[tr_idx][raw_cols].copy()
    X_g_va = train_df.iloc[va_idx][raw_cols].copy()
    for col in raw_cat:
        X_g_tr[col] = X_g_tr[col].astype(str)
        X_g_va[col] = X_g_va[col].astype(str)

    pre = ColumnTransformer([
        ("spline", SplineTransformer(n_knots=8, degree=3, include_bias=False), raw_num),
        ("poly", Pipeline([
            ("sc", StandardScaler()),
            ("pf", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
        ]), top_int),
        ("cat", OneHotEncoder(handle_unknown="ignore"), raw_cat),
    ])
    pipe = Pipeline([("pre", pre), ("clf", LogisticRegression(C=0.5, max_iter=100, solver="newton-cholesky"))])
    pipe.fit(X_g_tr, y[tr_idx])
    p_gam2 = pipe.predict_proba(X_g_va)[:, 1]
    print(f"[Spline-GAM + Top8 2-way] AUC={roc_auc_score(y[va_idx], p_gam2):.6f} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
