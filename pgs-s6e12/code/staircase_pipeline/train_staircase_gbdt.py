#!/usr/bin/env python3
"""
Stage 2 (Breakthrough): Shallow Residual GBDTs on Exact-Value Staircase Margins
+ Standalone Orig-Augmented Per-Value TE LightGBM.

Models (all on exact StratifiedKFold(5, shuffle=True, random_state=42)):
1. stair_res_lgb3 : LightGBM num_leaves=3 on nested staircase_lr_c01 init_score
2. stair_res_xgb2 : XGBoost max_depth=2 on nested staircase_lr_c01 base_margin
3. orig_te_lgb3   : Standalone LightGBM num_leaves=3 with raw 27 + floor/dec1/MI
                    tokens + strictly nested in-fold exact-value TE (incl.
                    monthly_income) + 5k orig rows appended inside each train fold
"""

import gc
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from scipy.special import expit
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
from sklearn.model_selection import StratifiedKFold

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
from features import resolve_competition_paths

DATA_DIR, OOF_DIR, SUB_DIR, _ = resolve_competition_paths()

FLOAT_COLS = [
    "salary_hike_pct",
    "years_at_company",
    "total_working_years",
    "years_since_promotion",
    "overtime_hours_per_week",
    "manager_support_score",
    "burnout_score",
    "engagement_score",
    "work_life_balance_score",
    "last_review_score",
    "perceived_ai_job_risk",
]

CAT_COLS = [
    "gender",
    "marital_status",
    "education_level",
    "department",
    "job_role",
    "work_mode",
    "uses_ai_tools_at_work",
]

TE_COLS = [
    "monthly_income",
    "burnout_score",
    "engagement_score",
    "work_life_balance_score",
    "manager_support_score",
    "overtime_hours_per_week",
    "salary_hike_pct",
    "commute_minutes",
    "years_at_company",
    "total_working_years",
    "years_since_promotion",
    "age",
]


def add_compact_token_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compact deterministic integer/decimal/chunk features for tree splits."""
    out = df.copy()
    for c in FLOAT_COLS:
        v = out[c].values.astype(np.float32)
        out[f"{c}_dec1"] = (np.round(v * 10.0).astype(np.int32) % 10).astype(np.int8)
    mi = out["monthly_income"].values.astype(np.int32)
    out["mi_d3"] = ((mi // 100) % 10).astype(np.int8)
    out["mi_d2"] = ((mi // 10) % 10).astype(np.int8)
    out["mi_d1"] = (mi % 10).astype(np.int8)
    return out


def compute_inner_oof_te(
    tr_keys: np.ndarray,
    tr_y: np.ndarray,
    va_keys: np.ndarray,
    te_keys: np.ndarray,
    smoothing: float,
    seed: int,
):
    """Strictly leak-free inner-5-fold smoothed target encoding."""
    prior = float(tr_y.mean())
    inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    tr_enc = np.full(len(tr_y), prior, dtype=np.float32)

    s_tr = pd.Series(tr_keys)
    for itr, iva in inner_skf.split(tr_keys, tr_y):
        df_i = pd.DataFrame({"k": tr_keys[itr], "y": tr_y[itr]})
        st = df_i.groupby("k")["y"].agg(["count", "sum"])
        m = (st["sum"] + smoothing * prior) / (st["count"] + smoothing)
        tr_enc[iva] = s_tr.iloc[iva].map(m).fillna(prior).values.astype(np.float32)

    df_full = pd.DataFrame({"k": tr_keys, "y": tr_y})
    st_full = df_full.groupby("k")["y"].agg(["count", "sum"])
    m_full = (st_full["sum"] + smoothing * prior) / (st_full["count"] + smoothing)
    va_enc = pd.Series(va_keys).map(m_full).fillna(prior).values.astype(np.float32)
    te_enc = pd.Series(te_keys).map(m_full).fillna(prior).values.astype(np.float32)
    return tr_enc, va_enc, te_enc


def main():
    t0 = time.time()
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    orig_df = pd.read_csv(DATA_DIR / "orig" / "employee_attrition_hr_2026.csv")

    y = (train_df["attrition"] == "Yes").astype(np.int32).values
    y_orig = (orig_df["attrition"] == "Yes").astype(np.int32).values
    raw_cols = [c for c in train_df.columns if c not in ("id", "attrition")]

    # Align orig columns to raw_cols
    X_orig_raw = orig_df[raw_cols].copy()
    X_tr_raw = train_df[raw_cols].copy()
    X_te_raw = test_df[raw_cols].copy()
    del train_df, test_df, orig_df
    gc.collect()

    # Encode categoricals consistently (vocabulary only, no target info)
    for c in CAT_COLS:
        cats = sorted(pd.concat([X_tr_raw[c], X_te_raw[c], X_orig_raw[c]]).astype(str).unique())
        X_tr_raw[c] = pd.Categorical(X_tr_raw[c].astype(str), categories=cats)
        X_te_raw[c] = pd.Categorical(X_te_raw[c].astype(str), categories=cats)
        X_orig_raw[c] = pd.Categorical(X_orig_raw[c].astype(str), categories=cats)

    # Compact features for residual models (raw 27 + dec1/MI digits; mi_log_freq added strictly per-fold!)
    X_tr_res = add_compact_token_features(X_tr_raw)
    X_te_res = add_compact_token_features(X_te_raw)

    # XGB numeric copy (codes for categoricals)
    X_tr_xgb = X_tr_res.copy()
    X_te_xgb = X_te_res.copy()
    for c in CAT_COLS:
        X_tr_xgb[c] = X_tr_xgb[c].cat.codes.astype(np.int32)
        X_te_xgb[c] = X_te_xgb[c].cat.codes.astype(np.int32)

    # Orig base features for standalone orig_te_lgb3
    X_orig_base = add_compact_token_features(X_orig_raw)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof_res_lgb3 = np.zeros(len(y), dtype=np.float32)
    test_res_lgb3 = np.zeros(len(X_te_raw), dtype=np.float32)
    oof_res_xgb2 = np.zeros(len(y), dtype=np.float32)
    test_res_xgb2 = np.zeros(len(X_te_raw), dtype=np.float32)
    oof_orig_te_lgb3 = np.zeros(len(y), dtype=np.float32)
    test_orig_te_lgb3 = np.zeros(len(X_te_raw), dtype=np.float32)

    aucs_l3, aucs_x2, aucs_ot = [], [], []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_tr_raw, y)):
        tf = time.time()
        y_tr, y_va = y[tr_idx], y[va_idx]

        # Strictly inductive per-fold unsupervised frequency (zero test coupling!)
        mi_freq_map = X_tr_raw["monthly_income"].iloc[tr_idx].value_counts()
        f_tr = np.log1p(X_tr_raw["monthly_income"].iloc[tr_idx].map(mi_freq_map).fillna(0)).values.astype(np.float32)
        f_va = np.log1p(X_tr_raw["monthly_income"].iloc[va_idx].map(mi_freq_map).fillna(0)).values.astype(np.float32)
        f_te = np.log1p(X_te_raw["monthly_income"].map(mi_freq_map).fillna(0)).values.astype(np.float32)
        f_or = np.log1p(X_orig_raw["monthly_income"].map(mi_freq_map).fillna(0)).values.astype(np.float32)

        X_tr_f = X_tr_res.iloc[tr_idx].copy()
        X_va_f = X_tr_res.iloc[va_idx].copy()
        X_te_f = X_te_res.copy()
        X_tr_f["mi_log_freq"] = f_tr
        X_va_f["mi_log_freq"] = f_va
        X_te_f["mi_log_freq"] = f_te

        X_tr_xf = X_tr_xgb.iloc[tr_idx].copy()
        X_va_xf = X_tr_xgb.iloc[va_idx].copy()
        X_te_xf = X_te_xgb.copy()
        X_tr_xf["mi_log_freq"] = f_tr
        X_va_xf["mi_log_freq"] = f_va
        X_te_xf["mi_log_freq"] = f_te

        # Load strictly leak-free inner nested staircase_lr_c01 margins
        z = np.load(OOF_DIR / f"nested_staircase_fold{fold}.npz")
        tr_margin = z["tr_logit"].astype(np.float64)
        va_margin = z["va_logit"].astype(np.float64)
        te_margin = z["te_logit"].astype(np.float64)

        # ---- 1. Residual LightGBM (num_leaves=3) on staircase margin ----
        dtr = lgb.Dataset(
            X_tr_f,
            label=y_tr,
            init_score=tr_margin,
            categorical_feature=CAT_COLS,
            free_raw_data=True,
        )
        dva = lgb.Dataset(
            X_va_f,
            label=y_va,
            init_score=va_margin,
            categorical_feature=CAT_COLS,
            reference=dtr,
            free_raw_data=True,
        )
        params_l3 = {
            "objective": "binary",
            "metric": "auc",
            "learning_rate": 0.05,
            "num_leaves": 3,
            "min_child_samples": 150,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.7,
            "reg_alpha": 1.0,
            "reg_lambda": 15.0,
            "cat_smooth": 50.0,
            "min_data_per_group": 500,
            "n_jobs": 8,
            "seed": 42 + fold,
            "verbose": -1,
        }
        tm = time.time()
        bst_l3 = lgb.train(
            params_l3,
            dtr,
            num_boost_round=5000,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(150, verbose=False)],
        )
        p_tr_l3 = expit(tr_margin + bst_l3.predict(X_tr_f, raw_score=True, num_iteration=bst_l3.best_iteration))
        p_va_l3 = expit(va_margin + bst_l3.predict(X_va_f, raw_score=True, num_iteration=bst_l3.best_iteration))
        p_te_l3 = expit(te_margin + bst_l3.predict(X_te_f, raw_score=True, num_iteration=bst_l3.best_iteration))
        oof_res_lgb3[va_idx] = p_va_l3.astype(np.float32)
        test_res_lgb3 += (p_te_l3 / skf.n_splits).astype(np.float32)
        a_l3_tr = roc_auc_score(y_tr, p_tr_l3)
        a_l3 = roc_auc_score(y_va, p_va_l3)
        aucs_l3.append(a_l3)
        print(f"  [F{fold} stair_res_lgb3] val={a_l3:.6f} tr={a_l3_tr:.6f} gap={a_l3_tr-a_l3:+.4f} it={bst_l3.best_iteration} ({time.time()-tm:.1f}s)", flush=True)
        del dtr, dva
        gc.collect()

        # ---- 2. Residual XGBoost (max_depth=2) on staircase margin ----
        xtr = xgb.DMatrix(X_tr_xf, label=y_tr, base_margin=tr_margin.astype(np.float32))
        xva = xgb.DMatrix(X_va_xf, label=y_va, base_margin=va_margin.astype(np.float32))
        xte = xgb.DMatrix(X_te_xf, base_margin=te_margin.astype(np.float32))
        params_x2 = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "tree_method": "hist",
            "learning_rate": 0.05,
            "max_depth": 2,
            "min_child_weight": 40.0,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
            "reg_alpha": 1.0,
            "reg_lambda": 20.0,
            "nthread": 8,
            "seed": 142 + fold,
        }
        tm = time.time()
        bst_x2 = xgb.train(
            params_x2,
            xtr,
            num_boost_round=5000,
            evals=[(xva, "va")],
            early_stopping_rounds=150,
            verbose_eval=False,
        )
        p_tr_x2 = bst_x2.predict(xtr, iteration_range=(0, bst_x2.best_iteration + 1))
        p_va_x2 = bst_x2.predict(xva, iteration_range=(0, bst_x2.best_iteration + 1))
        p_te_x2 = bst_x2.predict(xte, iteration_range=(0, bst_x2.best_iteration + 1))
        oof_res_xgb2[va_idx] = p_va_x2.astype(np.float32)
        test_res_xgb2 += (p_te_x2 / skf.n_splits).astype(np.float32)
        a_x2_tr = roc_auc_score(y_tr, p_tr_x2)
        a_x2 = roc_auc_score(y_va, p_va_x2)
        aucs_x2.append(a_x2)
        print(f"  [F{fold} stair_res_xgb2] val={a_x2:.6f} tr={a_x2_tr:.6f} gap={a_x2_tr-a_x2:+.4f} it={bst_x2.best_iteration} ({time.time()-tm:.1f}s)", flush=True)
        del xtr, xva, xte, X_tr_xf, X_va_xf, X_te_xf
        gc.collect()

        # ---- 3. Standalone orig-augmented exact-value TE LightGBM (leaves=3) ----
        # Append 5k orig rows strictly inside training fold
        X_or_f = X_orig_base.copy()
        X_or_f["mi_log_freq"] = f_or
        X_tr_ot = pd.concat([X_tr_f, X_or_f], axis=0, ignore_index=True)
        y_tr_ot = np.concatenate([y_tr, y_orig])
        X_va_ot = X_va_f.copy().reset_index(drop=True)
        X_te_ot = X_te_f.copy().reset_index(drop=True)
        del X_tr_f, X_va_f, X_te_f, X_or_f

        # Indicator so tree can distinguish synthetic vs original rows
        X_tr_ot["is_orig"] = np.concatenate([np.zeros(len(tr_idx), dtype=np.int8), np.ones(len(y_orig), dtype=np.int8)])
        X_va_ot["is_orig"] = np.zeros(len(va_idx), dtype=np.int8)
        X_te_ot["is_orig"] = np.zeros(len(X_te_ot), dtype=np.int8)

        # Strictly nested inner-5-fold smoothed exact-value TE (heavy smoothing for anti-overfit!)
        for ci, col in enumerate(TE_COLS):
            sm = 50.0 if col == "monthly_income" else 25.0
            tr_k = X_tr_ot[col].values
            va_k = X_va_ot[col].values
            te_k = X_te_ot[col].values
            tr_te, va_te, te_te = compute_inner_oof_te(tr_k, y_tr_ot, va_k, te_k, smoothing=sm, seed=300 + fold * 31 + ci)
            X_tr_ot[f"{col}_te"] = tr_te
            X_va_ot[f"{col}_te"] = va_te
            X_te_ot[f"{col}_te"] = te_te

        dtr_ot = lgb.Dataset(X_tr_ot, label=y_tr_ot, categorical_feature=CAT_COLS, free_raw_data=True)
        dva_ot = lgb.Dataset(X_va_ot, label=y_va, categorical_feature=CAT_COLS, reference=dtr_ot, free_raw_data=True)
        params_ot = {
            "objective": "binary",
            "metric": "auc",
            "learning_rate": 0.05,
            "num_leaves": 3,
            "min_child_samples": 150,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.6,
            "reg_alpha": 1.0,
            "reg_lambda": 15.0,
            "cat_smooth": 50.0,
            "min_data_per_group": 500,
            "n_jobs": 8,
            "seed": 242 + fold,
            "verbose": -1,
        }
        tm = time.time()
        bst_ot = lgb.train(
            params_ot,
            dtr_ot,
            num_boost_round=6000,
            valid_sets=[dva_ot],
            callbacks=[lgb.early_stopping(150, verbose=False)],
        )
        p_tr_ot = bst_ot.predict(X_tr_ot.iloc[:len(tr_idx)], num_iteration=bst_ot.best_iteration)
        p_va_ot = bst_ot.predict(X_va_ot, num_iteration=bst_ot.best_iteration)
        p_te_ot = bst_ot.predict(X_te_ot, num_iteration=bst_ot.best_iteration)
        oof_orig_te_lgb3[va_idx] = p_va_ot.astype(np.float32)
        test_orig_te_lgb3 += (p_te_ot / skf.n_splits).astype(np.float32)
        a_ot_tr = roc_auc_score(y_tr, p_tr_ot)
        a_ot = roc_auc_score(y_va, p_va_ot)
        aucs_ot.append(a_ot)
        print(f"  [F{fold} orig_te_lgb3  ] val={a_ot:.6f} tr={a_ot_tr:.6f} gap={a_ot_tr-a_ot:+.4f} it={bst_ot.best_iteration} ({time.time()-tm:.1f}s)", flush=True)
        del X_tr_ot, X_va_ot, X_te_ot, dtr_ot, dva_ot
        gc.collect()

        print(
            f"[Fold {fold}] "
            f"stair_res_lgb3={a_l3:.6f} (gap={a_l3_tr - a_l3:+.4f}, it={bst_l3.best_iteration}) | "
            f"stair_res_xgb2={a_x2:.6f} (gap={a_x2_tr - a_x2:+.4f}, it={bst_x2.best_iteration}) | "
            f"orig_te_lgb3={a_ot:.6f} (gap={a_ot_tr - a_ot:+.4f}, it={bst_ot.best_iteration}) | "
            f"({time.time() - tf:.1f}s)",
            flush=True,
        )

    for name, o, t, fa in [
        ("stair_res_lgb3", oof_res_lgb3, test_res_lgb3, aucs_l3),
        ("stair_res_xgb2", oof_res_xgb2, test_res_xgb2, aucs_x2),
        ("orig_te_lgb3", oof_orig_te_lgb3, test_orig_te_lgb3, aucs_ot),
    ]:
        np.save(OOF_DIR / f"oof_{name}.npy", o)
        np.save(OOF_DIR / f"test_{name}.npy", t)
        print(
            f">>> {name:16s} | Pooled AUC={roc_auc_score(y, o):.6f} | "
            f"Mean={np.mean(fa):.6f}±{np.std(fa):.6f} | "
            f"PR={average_precision_score(y, o):.6f} | LL={log_loss(y, o):.6f}",
            flush=True,
        )

    print(f"Total runtime: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
