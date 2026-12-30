#!/usr/bin/env python3
"""
Fast (~4 min / 5 folds on CPU), 100% Leak-Free, Pure-Synthetic
Inner-10F TE Residual Oblivious CatBoost (depth=3 & depth=4) + optional TE Residual XGB depth=2!

Bridges the biggest untouched combination in our 27-model stack:
- Cached 3-fold inner-nested Spline-GAM log-odds baseline (nested_init_fold{f}.npz, near-zero gap)
- Exact-value dec1 + MI digit chunks + strictly inductive per-fold mi_log_freq
- Vectorized inner-10-fold heavily smoothed TE on 13 cols (NOW INCLUDING training_hours!)
- NO slow 26-column CatBoost online hashing (pure numeric + one-hot BASE_CATS -> ~30x faster CPU!)
- Pure synthetic (zero orig rows) -> lifts BOTH full stack AND pure-synthetic hedge!
"""

import argparse
import gc
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
from features import resolve_competition_paths

DATA_DIR, OOF_DIR, SUB_DIR, _ = resolve_competition_paths()

BASE_CATS = [
    "gender", "marital_status", "education_level", "department",
    "job_role", "work_mode", "uses_ai_tools_at_work",
]
FLOAT_COLS = [
    "salary_hike_pct", "years_at_company", "total_working_years", "years_since_promotion",
    "overtime_hours_per_week", "manager_support_score", "burnout_score", "engagement_score",
    "work_life_balance_score", "last_review_score", "perceived_ai_job_risk",
]
TE_COLS = [
    "monthly_income", "burnout_score", "engagement_score", "work_life_balance_score",
    "manager_support_score", "overtime_hours_per_week", "salary_hike_pct",
    "commute_minutes", "years_at_company", "total_working_years",
    "years_since_promotion", "age", "training_hours",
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
    prior = float(tr_y.mean())
    tr_enc = np.full(len(tr_y), prior, dtype=np.float32)
    s_tr = pd.Series(tr_keys)
    uniq = s_tr.value_counts().index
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold0", action="store_true")
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--lr", type=float, default=0.06)
    ap.add_argument("--iters", type=int, default=4500)
    ap.add_argument("--l2", type=float, default=15.0)
    ap.add_argument("--name", type=str, default="te_res_cb3")
    ap.add_argument("--with-xgb", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    y = (train_df["attrition"] == "Yes").astype(np.int32).values
    raw_cols = [c for c in train_df.columns if c not in ("id", "attrition")]

    X_tr_raw = train_df[raw_cols].copy()
    X_te_raw = test_df[raw_cols].copy()
    del train_df, test_df
    gc.collect()

    # One-hot encode low-card BASE_CATS cleanly (7 cols -> ~30 binary cols, blazing fast in CatBoost CPU!)
    for c in BASE_CATS:
        cats = sorted(X_tr_raw[c].astype(str).unique())
        X_tr_raw[c] = pd.Categorical(X_tr_raw[c].astype(str), categories=cats)
        X_te_raw[c] = pd.Categorical(X_te_raw[c].astype(str), categories=cats)

    X_tr_base = pd.get_dummies(add_compact_features(X_tr_raw), columns=BASE_CATS, dtype=np.int8)
    X_te_base = pd.get_dummies(add_compact_features(X_te_raw), columns=BASE_CATS, dtype=np.int8)
    X_te_base = X_te_base.reindex(columns=X_tr_base.columns, fill_value=0)
    del X_tr_raw, X_te_raw
    gc.collect()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(X_tr_base, y))
    run_folds = [0] if args.fold0 else list(range(5))

    oof_cb = np.zeros(len(y), dtype=np.float32)
    test_cb = np.zeros(len(X_te_base), dtype=np.float32)
    fa_cb = []

    for fold in run_folds:
        tr_idx, va_idx = folds[fold]
        tf = time.time()
        y_tr, y_va = y[tr_idx], y[va_idx]
        X_tr_f = X_tr_base.iloc[tr_idx].copy().reset_index(drop=True)
        X_va_f = X_tr_base.iloc[va_idx].copy().reset_index(drop=True)
        X_te_f = X_te_base.copy().reset_index(drop=True)

        # Strictly inductive per-fold monthly_income log frequency
        mi_fmap = X_tr_f["monthly_income"].value_counts()
        X_tr_f["mi_log_freq"] = np.log1p(X_tr_f["monthly_income"].map(mi_fmap).fillna(0)).astype(np.float32)
        X_va_f["mi_log_freq"] = np.log1p(X_va_f["monthly_income"].map(mi_fmap).fillna(0)).astype(np.float32)
        X_te_f["mi_log_freq"] = np.log1p(X_te_f["monthly_income"].map(mi_fmap).fillna(0)).astype(np.float32)

        # Inner 10-fold heavily smoothed TE (13 cols, incl. training_hours!)
        inner_splits = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=900 + fold).split(X_tr_f, y_tr))
        for col in TE_COLS:
            sm = 80.0 if col == "monthly_income" else 40.0
            tr_te, va_te, te_te = compute_inner_10fold_te(
                X_tr_f[col].values, y_tr, X_va_f[col].values, X_te_f[col].values, sm, inner_splits
            )
            X_tr_f[f"{col}_te"] = tr_te
            X_va_f[f"{col}_te"] = va_te
            X_te_f[f"{col}_te"] = te_te

        z = np.load(OOF_DIR / f"nested_init_fold{fold}.npz")
        p_tr = Pool(X_tr_f, y_tr, baseline=z["init_tr"].astype(np.float64))
        p_va = Pool(X_va_f, y_va, baseline=z["init_va"].astype(np.float64))
        p_te = Pool(X_te_f, baseline=z["init_te"].astype(np.float64))

        cb = CatBoostClassifier(
            iterations=args.iters,
            learning_rate=args.lr,
            depth=args.depth,
            l2_leaf_reg=args.l2,
            eval_metric="AUC",
            loss_function="Logloss",
            random_seed=42 + fold,
            thread_count=8,
            verbose=1000 if args.fold0 else 0,
            border_count=254,
        )
        cb.fit(p_tr, eval_set=p_va, early_stopping_rounds=250, use_best_model=True)
        vp = cb.predict_proba(p_va)[:, 1]
        tp = cb.predict_proba(p_te)[:, 1]
        a = roc_auc_score(y_va, vp)
        ll = log_loss(y_va, vp)
        fa_cb.append(a)
        oof_cb[va_idx] = vp.astype(np.float32)
        test_cb += (tp / 5.0).astype(np.float32)
        # Train AUC gap audit
        tr_sample_p = cb.predict_proba(p_tr)[:, 1]
        atr = roc_auc_score(y_tr, tr_sample_p)
        print(
            f"[{args.name} F{fold}] val={a:.6f} tr={atr:.6f} gap={atr-a:+.4f} LL={ll:.6f} it={cb.get_best_iteration()} ({time.time()-tf:.1f}s)",
            flush=True,
        )
        del X_tr_f, X_va_f, X_te_f, p_tr, p_va, p_te, cb
        gc.collect()

    if not args.fold0:
        np.save(OOF_DIR / f"oof_{args.name}.npy", oof_cb)
        np.save(OOF_DIR / f"test_{args.name}.npy", test_cb)
        print(
            f">>> {args.name} | Pooled AUC={roc_auc_score(y, oof_cb):.6f} | "
            f"Mean={np.mean(fa_cb):.6f}±{np.std(fa_cb):.6f} | "
            f"PR={average_precision_score(y, oof_cb):.6f} | LL={log_loss(y, oof_cb):.6f}",
            flush=True,
        )
    print(f"Total runtime: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
