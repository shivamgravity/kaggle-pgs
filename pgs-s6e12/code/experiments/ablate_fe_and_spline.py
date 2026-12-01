#!/usr/bin/env python3
"""
Fold 0 Ablation Study for S6E12:
1. Raw LightGBM baseline
2. + Domain & group-relative features
3. + 1D Spline-GAM (fit strictly on Fold 0 train) -> Residual Boosting into shallow LightGBM
4. + In-fold smoothed target encoding
5. + Original HR Attrition 2026 dataset augmentation
"""

import sys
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

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
from features import add_domain_features, add_group_relative_features, compute_fold_target_encoding

ROOT_DIR = CODE_DIR.parent
DATA_DIR = ROOT_DIR / "dataset"


def eval_lgb_fold0(X_tr, y_tr, X_va, y_va, cat_cols, init_tr=None, init_va=None, num_leaves=31, lr=0.05, label="LGB"):
    t0 = time.time()
    X_tr_c = X_tr.copy()
    X_va_c = X_va.copy()
    for c in cat_cols:
        cats = sorted(X_tr_c[c].astype(str).unique())
        X_tr_c[c] = pd.Categorical(X_tr_c[c].astype(str), categories=cats)
        X_va_c[c] = pd.Categorical(X_va_c[c].astype(str), categories=cats)

    model = lgb.LGBMClassifier(
        n_estimators=4000,
        learning_rate=lr,
        num_leaves=num_leaves,
        min_child_samples=60,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=2.0,
        reg_lambda=10.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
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
    print(f"  [{label:38s}] Fold 0 AUC = {auc:.6f} | iter={model.best_iteration_:4d} ({time.time()-t0:.1f}s)", flush=True)
    return preds, auc


def main():
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    y = (train_df["attrition"] == "Yes").astype(np.int32).values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tr_idx, va_idx = next(skf.split(train_df, y))

    raw_feat_cols = [c for c in test_df.columns if c != "id"]
    raw_num = [c for c in raw_feat_cols if pd.api.types.is_numeric_dtype(train_df[c]) and not pd.api.types.is_bool_dtype(train_df[c])]
    raw_cat = [c for c in raw_feat_cols if c not in raw_num]

    print("=" * 80)
    print("S6E12 FOLD 0 ABLATION")
    print("=" * 80)

    # 1. Raw baseline
    p_raw, _ = eval_lgb_fold0(
        train_df.iloc[tr_idx][raw_feat_cols], y[tr_idx],
        train_df.iloc[va_idx][raw_feat_cols], y[va_idx],
        raw_cat, num_leaves=31, label="1. Raw LGBM (leaves=31)"
    )

    # 2. Domain + group-relative features
    tr_fe = add_domain_features(train_df)
    te_fe = add_domain_features(test_df)
    tr_fe, te_fe = add_group_relative_features(tr_fe, te_fe)
    fe_cols = [c for c in te_fe.columns if c != "id"]
    fe_cat = [c for c in fe_cols if not pd.api.types.is_numeric_dtype(tr_fe[c]) or pd.api.types.is_bool_dtype(tr_fe[c])]
    fe_num = [c for c in fe_cols if c not in fe_cat]

    p_fe31, _ = eval_lgb_fold0(
        tr_fe.iloc[tr_idx][fe_cols], y[tr_idx],
        tr_fe.iloc[va_idx][fe_cols], y[va_idx],
        fe_cat, num_leaves=31, label="2a. FE LGBM (leaves=31)"
    )
    p_fe15, _ = eval_lgb_fold0(
        tr_fe.iloc[tr_idx][fe_cols], y[tr_idx],
        tr_fe.iloc[va_idx][fe_cols], y[va_idx],
        fe_cat, num_leaves=15, label="2b. FE LGBM (leaves=15)"
    )

    # 3. Fit Spline-GLM strictly inside Fold 0 train using inner 4-fold OOF for init_score
    t0 = time.time()
    inner_skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=100)
    X_gam_tr = tr_fe.iloc[tr_idx][fe_cols].copy()
    X_gam_va = tr_fe.iloc[va_idx][fe_cols].copy()
    for c in fe_cat:
        X_gam_tr[c] = X_gam_tr[c].astype(str)
        X_gam_va[c] = X_gam_va[c].astype(str)

    gam_cols_num = raw_num + [
        "burnout_minus_engage", "burnout_div_engage", "burnout_x_engage_gap",
        "overtime_x_burnout", "overtime_div_wlb", "wellbeing_index",
        "income_per_level", "log_monthly_income", "hike_x_perf",
        "promo_stagnation_ratio", "effective_commute", "weekly_burden_hours",
        "monthly_income_z_job_role_job_level",
    ]
    pre_gam = ColumnTransformer([
        ("spline", SplineTransformer(n_knots=7, degree=3, include_bias=False), gam_cols_num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), fe_cat),
    ])

    inner_oof_p = np.zeros(len(tr_idx), dtype=np.float64)
    va_preds_gam = np.zeros(len(va_idx), dtype=np.float64)
    for in_tr, in_va in inner_skf.split(X_gam_tr, y[tr_idx]):
        pipe = Pipeline([("pre", pre_gam), ("clf", LogisticRegression(C=0.2, max_iter=500, solver="lbfgs"))])
        pipe.fit(X_gam_tr.iloc[in_tr], y[tr_idx][in_tr])
        inner_oof_p[in_va] = pipe.predict_proba(X_gam_tr.iloc[in_va])[:, 1]
        va_preds_gam += pipe.predict_proba(X_gam_va)[:, 1] / 4.0

    gam_auc = roc_auc_score(y[va_idx], va_preds_gam)
    print(f"  [3a. Rich Spline-GAM (Fold 0)         ] Fold 0 AUC = {gam_auc:.6f} ({time.time()-t0:.1f}s)", flush=True)

    init_tr = logit(np.clip(inner_oof_p, 1e-5, 1.0 - 1e-5))
    init_va = logit(np.clip(va_preds_gam, 1e-5, 1.0 - 1e-5))

    p_res15, _ = eval_lgb_fold0(
        tr_fe.iloc[tr_idx][fe_cols], y[tr_idx],
        tr_fe.iloc[va_idx][fe_cols], y[va_idx],
        fe_cat, init_tr=init_tr, init_va=init_va, num_leaves=15, lr=0.03,
        label="3b. Spline-GLM Residual LGBM (l=15)"
    )
    p_res7, _ = eval_lgb_fold0(
        tr_fe.iloc[tr_idx][fe_cols], y[tr_idx],
        tr_fe.iloc[va_idx][fe_cols], y[va_idx],
        fe_cat, init_tr=init_tr, init_va=init_va, num_leaves=7, lr=0.04,
        label="3c. Spline-GLM Residual LGBM (l=7)"
    )

    # 4. Add Original dataset to Fold 0 training set
    orig_path = DATA_DIR / "orig/employee_attrition_hr_2026.csv"
    if orig_path.exists():
        orig_df = pd.read_csv(orig_path)
        orig_y = (orig_df["attrition"] == "Yes").astype(np.int32).values
        orig_fe = add_domain_features(orig_df)
        orig_fe, _ = add_group_relative_features(orig_fe, test_df.pipe(add_domain_features))
        X_tr_plus = pd.concat([tr_fe.iloc[tr_idx][fe_cols], orig_fe[fe_cols]], axis=0, ignore_index=True)
        y_tr_plus = np.concatenate([y[tr_idx], orig_y])
        p_orig, _ = eval_lgb_fold0(
            X_tr_plus, y_tr_plus,
            tr_fe.iloc[va_idx][fe_cols], y[va_idx],
            fe_cat, num_leaves=15, label="4. FE LGBM + Orig 5k rows (l=15)"
        )

    print(f"\nBlend check (50% FE_LGB15 + 50% Residual_LGB15): {roc_auc_score(y[va_idx], 0.5*p_fe15 + 0.5*p_res15):.6f}")
    print(f"Blend check (40% FE_LGB15 + 40% Residual_LGB15 + 20% GAM): {roc_auc_score(y[va_idx], 0.4*p_fe15 + 0.4*p_res15 + 0.2*va_preds_gam):.6f}")


if __name__ == "__main__":
    main()
