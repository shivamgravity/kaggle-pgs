#!/usr/bin/env python3
"""
Fast Surgical Fold 0 Ablation for S6E12:
Tests each hypothesis in isolation so we never suffer feature dilution.
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "dataset"


def fit_lgb(X_tr, y_tr, X_va, y_va, cat_cols, label, init_tr=None, init_va=None, **kw):
    t0 = time.time()
    X_tr_c = X_tr.copy()
    X_va_c = X_va.copy()
    for c in cat_cols:
        cats = sorted(X_tr_c[c].astype(str).unique())
        X_tr_c[c] = pd.Categorical(X_tr_c[c].astype(str), categories=cats)
        X_va_c[c] = pd.Categorical(X_va_c[c].astype(str), categories=cats)

    params = dict(
        n_estimators=5000,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=2.0,
        reg_lambda=10.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    params.update(kw)
    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_tr_c,
        y_tr,
        init_score=init_tr,
        eval_set=[(X_va_c, y_va)],
        eval_init_score=[init_va] if init_va is not None else None,
        eval_metric="auc",
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    if init_va is not None:
        raw_va = model.predict(X_va_c, raw_score=True) + init_va
        preds = 1.0 / (1.0 + np.exp(-raw_va))
    else:
        preds = model.predict_proba(X_va_c)[:, 1]
    auc = roc_auc_score(y_va, preds)
    print(f"  [{label:44s}] AUC={auc:.6f} | iter={model.best_iteration_:4d} ({time.time()-t0:.1f}s)", flush=True)
    return preds, auc


def add_minimal_clean_fe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    is_remote = (out["work_mode"] == "Remote").astype(np.int8)
    uses_ai = out["uses_ai_tools_at_work"].astype(np.int8)
    out["burnout_minus_engage"] = (out["burnout_score"] - out["engagement_score"]).astype(np.float32)
    out["wellbeing_index"] = (
        out["engagement_score"] + out["manager_support_score"] + out["work_life_balance_score"] - out["burnout_score"]
    ).astype(np.float32)
    out["overtime_div_wlb"] = (out["overtime_hours_per_week"] / (out["work_life_balance_score"] + 0.5)).astype(np.float32)
    out["income_per_level"] = (out["monthly_income"] / out["job_level"]).astype(np.float32)
    out["promo_stagnation_ratio"] = (out["years_since_promotion"] / (out["years_at_company"] + 0.5)).astype(np.float32)
    out["effective_commute"] = (out["commute_minutes"] * (1 - is_remote)).astype(np.float32)
    out["is_remote_zero_commute"] = ((out["work_mode"] == "Remote") & (out["commute_minutes"] == 0)).astype(np.int8)
    out["ai_fear_unequipped"] = (out["perceived_ai_job_risk"] * (1 - uses_ai)).astype(np.float32)
    return out


def main():
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    y = (train_df["attrition"] == "Yes").astype(np.int32).values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tr_idx, va_idx = next(skf.split(train_df, y))

    raw_cols = [c for c in train_df.columns if c not in ("id", "attrition")]
    raw_num = [c for c in raw_cols if pd.api.types.is_numeric_dtype(train_df[c]) and not pd.api.types.is_bool_dtype(train_df[c])]
    raw_cat = [c for c in raw_cols if c not in raw_num]

    print("=" * 80)
    print("S6E12 SURGICAL FOLD 0 ABLATION")
    print("=" * 80)

    # A. Regularization & tree depth sweep on RAW 27 features
    p_base, _ = fit_lgb(train_df.iloc[tr_idx][raw_cols], y[tr_idx], train_df.iloc[va_idx][raw_cols], y[va_idx],
                        raw_cat, "A1. Raw LGBM (leaves=31, mcs=100)")
    p_l15, _ = fit_lgb(train_df.iloc[tr_idx][raw_cols], y[tr_idx], train_df.iloc[va_idx][raw_cols], y[va_idx],
                       raw_cat, "A2. Raw LGBM (leaves=15, cat_smooth=50)",
                       num_leaves=15, cat_smooth=50.0, min_data_per_group=500, lr=0.04)
    p_l7, _ = fit_lgb(train_df.iloc[tr_idx][raw_cols], y[tr_idx], train_df.iloc[va_idx][raw_cols], y[va_idx],
                      raw_cat, "A3. Raw LGBM (leaves=7, cat_smooth=50)",
                      num_leaves=7, cat_smooth=50.0, min_data_per_group=500, lr=0.05)

    # B. Minimal clean FE (no extra categoricals)
    tr_min = add_minimal_clean_fe(train_df[raw_cols])
    min_cols = list(tr_min.columns)
    p_min15, _ = fit_lgb(tr_min.iloc[tr_idx][min_cols], y[tr_idx], tr_min.iloc[va_idx][min_cols], y[va_idx],
                         raw_cat, "B1. Minimal FE LGBM (leaves=15, cat_s=50)",
                         num_leaves=15, cat_smooth=50.0, min_data_per_group=500, lr=0.04)

    # C. Fast Spline-GAM (newton-cholesky) -> Residual LGBM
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
        pipe = Pipeline([
            ("pre", pre_gam),
            ("clf", LogisticRegression(C=0.5, max_iter=100, solver="newton-cholesky")),
        ])
        pipe.fit(X_gam_tr.iloc[in_tr], y[tr_idx][in_tr])
        inner_oof[in_va] = pipe.predict_proba(X_gam_tr.iloc[in_va])[:, 1]
        va_gam += pipe.predict_proba(X_gam_va)[:, 1] / 4.0
    print(f"  [C0. 4-Fold Spline-GAM (newton-cholesky)    ] AUC={roc_auc_score(y[va_idx], va_gam):.6f} ({time.time()-t0:.1f}s)", flush=True)

    init_tr = logit(np.clip(inner_oof, 1e-5, 1.0 - 1e-5))
    init_va = logit(np.clip(va_gam, 1e-5, 1.0 - 1e-5))

    p_res15, _ = fit_lgb(train_df.iloc[tr_idx][raw_cols], y[tr_idx], train_df.iloc[va_idx][raw_cols], y[va_idx],
                         raw_cat, "C1. Spline-GAM Residual LGBM (raw, l=15)",
                         init_tr=init_tr, init_va=init_va, num_leaves=15, cat_smooth=50.0, min_data_per_group=500, lr=0.04)
    p_res7, _ = fit_lgb(train_df.iloc[tr_idx][raw_cols], y[tr_idx], train_df.iloc[va_idx][raw_cols], y[va_idx],
                        raw_cat, "C2. Spline-GAM Residual LGBM (raw, l=7)",
                        init_tr=init_tr, init_va=init_va, num_leaves=7, cat_smooth=50.0, min_data_per_group=500, lr=0.05)

    # D. Blend checks
    for w_res in [0.0, 0.3, 0.5, 0.7, 1.0]:
        b = (1 - w_res) * p_l15 + w_res * p_res15
        print(f"  Blend ({1-w_res:.1f} A2_L15 + {w_res:.1f} C1_ResL15) = {roc_auc_score(y[va_idx], b):.6f}")


if __name__ == "__main__":
    main()
