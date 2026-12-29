#!/usr/bin/env python3
"""
Low-Gap, Leak-Free 5-Fold Orig-Augmented Exact-Value TE GBDTs:
1. orig_te_lgb3 (LightGBM num_leaves=3)
2. orig_te_xgb2 (XGBoost max_depth=2)

Anti-overfitting safeguards:
- Inner 10-fold OOF target encoding strictly inside each training fold
  (minimal variance gap vs. validation fold).
- Heavy empirical-Bayes smoothing (sm=80 for monthly_income, sm=40 otherwise).
- 5k original HR rows appended strictly to training folds with is_orig=1;
  validation early stopping uses 100% pure synthetic competition rows.
- Strictly inductive per-fold mi_log_freq (zero test-set coupling).
- Logs train vs. val AUC gap on every fold for live overfitting audits.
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


def add_compact_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in FLOAT_COLS:
        v = out[c].values.astype(np.float32)
        out[f"{c}_dec1"] = (np.round(v * 10.0).astype(np.int32) % 10).astype(np.int8)
    mi = out["monthly_income"].values.astype(np.int32)
    out["mi_d3"] = ((mi // 100) % 10).astype(np.int8)
    out["mi_d2"] = ((mi // 10) % 10).astype(np.int8)
    out["mi_d1"] = (mi % 10).astype(np.int8)
    return out


def compute_inner_10fold_te(tr_keys, tr_y, va_keys, te_keys, smoothing: float, inner_splits):
    """Fast vectorized inner-10-fold heavily smoothed TE."""
    prior = float(tr_y.mean())
    tr_enc = np.full(len(tr_y), prior, dtype=np.float32)

    # Map keys to contiguous ints for fast bincount
    s_tr = pd.Series(tr_keys)
    full_counts = s_tr.value_counts()
    uniq = full_counts.index
    idx_map = {k: i for i, k in enumerate(uniq)}
    n_k = len(uniq)
    tr_codes = s_tr.map(idx_map).values.astype(np.int32)
    va_codes = pd.Series(va_keys).map(idx_map).fillna(-1).values.astype(np.int32)
    te_codes = pd.Series(te_keys).map(idx_map).fillna(-1).values.astype(np.int32)

    tot_cnt = np.bincount(tr_codes, minlength=n_k).astype(np.float64)
    tot_sum = np.bincount(tr_codes, weights=tr_y, minlength=n_k).astype(np.float64)

    for _, iva in inner_splits:
        c_va = np.bincount(tr_codes[iva], minlength=n_k).astype(np.float64)
        s_va = np.bincount(tr_codes[iva], weights=tr_y[iva], minlength=n_k).astype(np.float64)
        rates = (tot_sum - s_va + smoothing * prior) / (tot_cnt - c_va + smoothing)
        tr_enc[iva] = rates[tr_codes[iva]].astype(np.float32)

    full_rates = (tot_sum + smoothing * prior) / (tot_cnt + smoothing)
    va_enc = np.where(va_codes >= 0, full_rates[np.maximum(va_codes, 0)], prior).astype(np.float32)
    te_enc = np.where(te_codes >= 0, full_rates[np.maximum(te_codes, 0)], prior).astype(np.float32)
    return tr_enc, va_enc, te_enc


def main():
    t0 = time.time()
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    orig_df = pd.read_csv(DATA_DIR / "orig" / "employee_attrition_hr_2026.csv")

    y = (train_df["attrition"] == "Yes").astype(np.int32).values
    y_orig = (orig_df["attrition"] == "Yes").astype(np.int32).values
    raw_cols = [c for c in train_df.columns if c not in ("id", "attrition")]

    X_tr_raw = train_df[raw_cols].copy()
    X_te_raw = test_df[raw_cols].copy()
    X_or_raw = orig_df[raw_cols].copy()
    del train_df, test_df, orig_df
    gc.collect()

    for c in CAT_COLS:
        cats = sorted(pd.concat([X_tr_raw[c], X_te_raw[c], X_or_raw[c]]).astype(str).unique())
        X_tr_raw[c] = pd.Categorical(X_tr_raw[c].astype(str), categories=cats)
        X_te_raw[c] = pd.Categorical(X_te_raw[c].astype(str), categories=cats)
        X_or_raw[c] = pd.Categorical(X_or_raw[c].astype(str), categories=cats)

    X_tr_base = add_compact_features(X_tr_raw)
    X_te_base = add_compact_features(X_te_raw)
    X_or_base = add_compact_features(X_or_raw)
    del X_tr_raw, X_te_raw, X_or_raw
    gc.collect()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_lgb = np.zeros(len(y), dtype=np.float32)
    test_lgb = np.zeros(len(X_te_base), dtype=np.float32)
    oof_xgb = np.zeros(len(y), dtype=np.float32)
    test_xgb = np.zeros(len(X_te_base), dtype=np.float32)
    fa_l, fa_x = [], []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_tr_base, y)):
        tf = time.time()
        y_tr_syn = y[tr_idx]
        y_va = y[va_idx]

        # Append 5k orig rows strictly inside train fold
        X_tr_f = pd.concat([X_tr_base.iloc[tr_idx], X_or_base], axis=0, ignore_index=True)
        y_tr = np.concatenate([y_tr_syn, y_orig])
        X_va_f = X_tr_base.iloc[va_idx].copy().reset_index(drop=True)
        X_te_f = X_te_base.copy().reset_index(drop=True)

        # Strictly inductive per-fold monthly_income frequency (fit on tr_idx only!)
        mi_fmap = X_tr_base["monthly_income"].iloc[tr_idx].value_counts()
        X_tr_f["mi_log_freq"] = np.log1p(X_tr_f["monthly_income"].map(mi_fmap).fillna(0)).astype(np.float32)
        X_va_f["mi_log_freq"] = np.log1p(X_va_f["monthly_income"].map(mi_fmap).fillna(0)).astype(np.float32)
        X_te_f["mi_log_freq"] = np.log1p(X_te_f["monthly_income"].map(mi_fmap).fillna(0)).astype(np.float32)

        X_tr_f["is_orig"] = np.concatenate([np.zeros(len(tr_idx), dtype=np.int8), np.ones(len(y_orig), dtype=np.int8)])
        X_va_f["is_orig"] = np.zeros(len(va_idx), dtype=np.int8)
        X_te_f["is_orig"] = np.zeros(len(X_te_f), dtype=np.int8)

        # Shared inner-10-fold splits strictly inside training fold
        inner_skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=500 + fold)
        inner_splits = list(inner_skf.split(X_tr_f, y_tr))

        te_t0 = time.time()
        for col in TE_COLS:
            sm = 80.0 if col == "monthly_income" else 40.0
            tr_te, va_te, te_te = compute_inner_10fold_te(
                X_tr_f[col].values, y_tr, X_va_f[col].values, X_te_f[col].values, sm, inner_splits
            )
            X_tr_f[f"{col}_te"] = tr_te
            X_va_f[f"{col}_te"] = va_te
            X_te_f[f"{col}_te"] = te_te
        print(f"  [F{fold} TE built in {time.time()-te_t0:.1f}s] shape={X_tr_f.shape}", flush=True)

        # ---- 1. LightGBM num_leaves=3 ----
        dtr = lgb.Dataset(X_tr_f, label=y_tr, categorical_feature=CAT_COLS, free_raw_data=True)
        dva = lgb.Dataset(X_va_f, label=y_va, categorical_feature=CAT_COLS, reference=dtr, free_raw_data=True)
        tm = time.time()
        bst_l = lgb.train(
            {
                "objective": "binary",
                "metric": "auc",
                "learning_rate": 0.05,
                "num_leaves": 3,
                "min_child_samples": 200,
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.5,
                "reg_alpha": 2.0,
                "reg_lambda": 25.0,
                "cat_smooth": 60.0,
                "min_data_per_group": 500,
                "n_jobs": 8,
                "seed": 42 + fold,
                "verbose": -1,
            },
            dtr,
            num_boost_round=6000,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(150, verbose=False)],
        )
        p_tr_l = bst_l.predict(X_tr_f.iloc[:len(tr_idx)], num_iteration=bst_l.best_iteration)
        p_va_l = bst_l.predict(X_va_f, num_iteration=bst_l.best_iteration)
        p_te_l = bst_l.predict(X_te_f, num_iteration=bst_l.best_iteration)
        oof_lgb[va_idx] = p_va_l.astype(np.float32)
        test_lgb += (p_te_l / skf.n_splits).astype(np.float32)
        al_tr = roc_auc_score(y_tr_syn, p_tr_l)
        al = roc_auc_score(y_va, p_va_l)
        fa_l.append(al)
        print(f"  [F{fold} orig_te_lgb3] val={al:.6f} tr={al_tr:.6f} gap={al_tr-al:+.4f} it={bst_l.best_iteration} ({time.time()-tm:.1f}s)", flush=True)
        del dtr, dva, bst_l
        gc.collect()

        # ---- 2. XGBoost max_depth=2 (same clean TE table!) ----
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
                "max_depth": 2,
                "min_child_weight": 50.0,
                "subsample": 0.8,
                "colsample_bytree": 0.5,
                "reg_alpha": 2.0,
                "reg_lambda": 30.0,
                "nthread": 8,
                "seed": 142 + fold,
            },
            xtr,
            num_boost_round=6000,
            evals=[(xva, "va")],
            early_stopping_rounds=150,
            verbose_eval=False,
        )
        p_tr_x = bst_x.predict(xgb.DMatrix(X_tr_f.iloc[:len(tr_idx)]), iteration_range=(0, bst_x.best_iteration + 1))
        p_va_x = bst_x.predict(xva, iteration_range=(0, bst_x.best_iteration + 1))
        p_te_x = bst_x.predict(xte, iteration_range=(0, bst_x.best_iteration + 1))
        oof_xgb[va_idx] = p_va_x.astype(np.float32)
        test_xgb += (p_te_x / skf.n_splits).astype(np.float32)
        ax_tr = roc_auc_score(y_tr_syn, p_tr_x)
        ax = roc_auc_score(y_va, p_va_x)
        fa_x.append(ax)
        print(f"  [F{fold} orig_te_xgb2] val={ax:.6f} tr={ax_tr:.6f} gap={ax_tr-ax:+.4f} it={bst_x.best_iteration} ({time.time()-tm:.1f}s) | fold={time.time()-tf:.1f}s", flush=True)
        del X_tr_f, X_va_f, X_te_f, xtr, xva, xte, bst_x
        gc.collect()

    for name, o, t, fa in [
        ("orig_te_lgb3", oof_lgb, test_lgb, fa_l),
        ("orig_te_xgb2", oof_xgb, test_xgb, fa_x),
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
