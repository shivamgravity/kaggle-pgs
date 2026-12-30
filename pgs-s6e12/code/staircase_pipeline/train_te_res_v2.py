#!/usr/bin/env python3
"""
Pure-Synthetic TE-Residual Deeper Trio (100% leak-free, zero orig rows, CPU):
Exploits our #1 winning formula (cached 3-fold inner-nested Spline-GAM baseline +
inner-10F heavily smoothed exact-token TE on 13 cols incl. training_hours + inductive mi_log_freq)
with one step richer interaction capacity across all 3 orthogonal tree families:
1. te_res_lgb4 (LightGBM num_leaves=4, stronger reg_lambda=35, min_child_samples=300)
2. te_res_xgb3 (XGBoost max_depth=3, min_child_weight=80, reg_lambda=45)
3. te_res_cb5  (CatBoost CPU depth=5, l2_leaf_reg=40, one-hot BASE_CATS)

Logs train vs val AUC gap on every fold for live overfitting audit.
"""

import gc
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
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
    t0 = time.time()
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    y = (train_df["attrition"] == "Yes").astype(np.int32).values
    raw_cols = [c for c in train_df.columns if c not in ("id", "attrition")]

    X_tr_raw = train_df[raw_cols].copy()
    X_te_raw = test_df[raw_cols].copy()
    del train_df, test_df
    gc.collect()

    for c in BASE_CATS:
        cats = sorted(X_tr_raw[c].astype(str).unique())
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
    oof_cb5 = np.zeros(len(y), dtype=np.float32)
    test_cb5 = np.zeros(len(X_te_base), dtype=np.float32)
    fa_l, fa_x, fa_c = [], [], []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_tr_base, y)):
        tf = time.time()
        y_tr, y_va = y[tr_idx], y[va_idx]
        X_tr_f = X_tr_base.iloc[tr_idx].copy().reset_index(drop=True)
        X_va_f = X_tr_base.iloc[va_idx].copy().reset_index(drop=True)
        X_te_f = X_te_base.copy().reset_index(drop=True)

        mi_fmap = X_tr_f["monthly_income"].value_counts()
        X_tr_f["mi_log_freq"] = np.log1p(X_tr_f["monthly_income"].map(mi_fmap).fillna(0)).astype(np.float32)
        X_va_f["mi_log_freq"] = np.log1p(X_va_f["monthly_income"].map(mi_fmap).fillna(0)).astype(np.float32)
        X_te_f["mi_log_freq"] = np.log1p(X_te_f["monthly_income"].map(mi_fmap).fillna(0)).astype(np.float32)

        inner_splits = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=1100 + fold).split(X_tr_f, y_tr))
        for col in TE_COLS:
            sm = 80.0 if col == "monthly_income" else 40.0
            tr_te, va_te, te_te = compute_inner_10fold_te(
                X_tr_f[col].values, y_tr, X_va_f[col].values, X_te_f[col].values, sm, inner_splits
            )
            X_tr_f[f"{col}_te"] = tr_te
            X_va_f[f"{col}_te"] = va_te
            X_te_f[f"{col}_te"] = te_te

        z = np.load(OOF_DIR / f"nested_init_fold{fold}.npz")
        init_tr = z["init_tr"].astype(np.float64)
        init_va = z["init_va"].astype(np.float64)
        init_te = z["init_te"].astype(np.float64)

        # 1. Residual TE LightGBM leaves=4
        dtr = lgb.Dataset(X_tr_f, label=y_tr, init_score=init_tr, categorical_feature=BASE_CATS, free_raw_data=True)
        dva = lgb.Dataset(X_va_f, label=y_va, init_score=init_va, categorical_feature=BASE_CATS, reference=dtr, free_raw_data=True)
        bst_l = lgb.train(
            {
                "objective": "binary", "metric": "auc", "learning_rate": 0.04, "num_leaves": 4,
                "min_child_samples": 300, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.45,
                "reg_alpha": 3.0, "reg_lambda": 35.0, "cat_smooth": 60.0, "min_data_per_group": 500,
                "n_jobs": 8, "seed": 542 + fold, "verbose": -1,
            },
            dtr, num_boost_round=5000, valid_sets=[dva], callbacks=[lgb.early_stopping(150, verbose=False)],
        )
        raw_va_l = init_va + bst_l.predict(X_va_f, raw_score=True, num_iteration=bst_l.best_iteration)
        raw_te_l = init_te + bst_l.predict(X_te_f, raw_score=True, num_iteration=bst_l.best_iteration)
        raw_tr_l = init_tr + bst_l.predict(X_tr_f, raw_score=True, num_iteration=bst_l.best_iteration)
        pva_l = 1.0 / (1.0 + np.exp(-np.clip(raw_va_l, -20, 20)))
        pte_l = 1.0 / (1.0 + np.exp(-np.clip(raw_te_l, -20, 20)))
        ptr_l = 1.0 / (1.0 + np.exp(-np.clip(raw_tr_l, -20, 20)))
        oof_lgb[va_idx] = pva_l.astype(np.float32)
        test_lgb += (pte_l / 5.0).astype(np.float32)
        al, al_tr = roc_auc_score(y_va, pva_l), roc_auc_score(y_tr, ptr_l)
        fa_l.append(al)
        print(f"  [F{fold} te_res_lgb4] val={al:.6f} tr={al_tr:.6f} gap={al_tr-al:+.4f} LL={log_loss(y_va, pva_l):.6f} it={bst_l.best_iteration}", flush=True)
        del dtr, dva, bst_l; gc.collect()

        # 2. One-hot frame for CatBoost depth=5
        X_tr_oh = pd.get_dummies(X_tr_f, columns=BASE_CATS, dtype=np.int8)
        X_va_oh = pd.get_dummies(X_va_f, columns=BASE_CATS, dtype=np.int8).reindex(columns=X_tr_oh.columns, fill_value=0)
        X_te_oh = pd.get_dummies(X_te_f, columns=BASE_CATS, dtype=np.int8).reindex(columns=X_tr_oh.columns, fill_value=0)
        p_tr_cb = Pool(X_tr_oh, y_tr, baseline=init_tr)
        p_va_cb = Pool(X_va_oh, y_va, baseline=init_va)
        p_te_cb = Pool(X_te_oh, baseline=init_te)
        cb = CatBoostClassifier(
            iterations=4000, learning_rate=0.045, depth=5, l2_leaf_reg=40.0,
            eval_metric="AUC", loss_function="Logloss", random_seed=642 + fold,
            thread_count=8, verbose=0, border_count=254,
        )
        cb.fit(p_tr_cb, eval_set=p_va_cb, early_stopping_rounds=220, use_best_model=True)
        pva_c = cb.predict_proba(p_va_cb)[:, 1]
        pte_c = cb.predict_proba(p_te_cb)[:, 1]
        ptr_c = cb.predict_proba(p_tr_cb)[:, 1]
        oof_cb5[va_idx] = pva_c.astype(np.float32)
        test_cb5 += (pte_c / 5.0).astype(np.float32)
        ac, ac_tr = roc_auc_score(y_va, pva_c), roc_auc_score(y_tr, ptr_c)
        fa_c.append(ac)
        print(f"  [F{fold} te_res_cb5 ] val={ac:.6f} tr={ac_tr:.6f} gap={ac_tr-ac:+.4f} LL={log_loss(y_va, pva_c):.6f} it={cb.get_best_iteration()}", flush=True)
        del X_tr_oh, X_va_oh, X_te_oh, p_tr_cb, p_va_cb, p_te_cb, cb; gc.collect()

        # 3. Residual TE XGBoost max_depth=3
        for c in BASE_CATS:
            X_tr_f[c] = X_tr_f[c].cat.codes.astype(np.int32)
            X_va_f[c] = X_va_f[c].cat.codes.astype(np.int32)
            X_te_f[c] = X_te_f[c].cat.codes.astype(np.int32)
        xtr = xgb.DMatrix(X_tr_f, label=y_tr, base_margin=init_tr.astype(np.float32))
        xva = xgb.DMatrix(X_va_f, label=y_va, base_margin=init_va.astype(np.float32))
        xte = xgb.DMatrix(X_te_f, base_margin=init_te.astype(np.float32))
        bst_x = xgb.train(
            {
                "objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist",
                "learning_rate": 0.04, "max_depth": 3, "min_child_weight": 80.0,
                "subsample": 0.8, "colsample_bytree": 0.45, "reg_alpha": 3.0, "reg_lambda": 45.0,
                "nthread": 8, "seed": 742 + fold,
            },
            xtr, num_boost_round=5000, evals=[(xva, "va")], early_stopping_rounds=150, verbose_eval=False,
        )
        pva_x = bst_x.predict(xva, iteration_range=(0, bst_x.best_iteration + 1))
        pte_x = bst_x.predict(xte, iteration_range=(0, bst_x.best_iteration + 1))
        ptr_x = bst_x.predict(xtr, iteration_range=(0, bst_x.best_iteration + 1))
        oof_xgb[va_idx] = pva_x.astype(np.float32)
        test_xgb += (pte_x / 5.0).astype(np.float32)
        ax, ax_tr = roc_auc_score(y_va, pva_x), roc_auc_score(y_tr, ptr_x)
        fa_x.append(ax)
        print(f"  [F{fold} te_res_xgb3] val={ax:.6f} tr={ax_tr:.6f} gap={ax_tr-ax:+.4f} LL={log_loss(y_va, pva_x):.6f} it={bst_x.best_iteration} | fold={time.time()-tf:.1f}s", flush=True)
        del X_tr_f, X_va_f, X_te_f, xtr, xva, xte, bst_x; gc.collect()

    for nm, o, t, fa in [
        ("te_res_lgb4", oof_lgb, test_lgb, fa_l),
        ("te_res_cb5", oof_cb5, test_cb5, fa_c),
        ("te_res_xgb3", oof_xgb, test_xgb, fa_x),
    ]:
        np.save(OOF_DIR / f"oof_{nm}.npy", o)
        np.save(OOF_DIR / f"test_{nm}.npy", t)
        print(f">>> {nm:14s} | Pooled AUC={roc_auc_score(y, o):.6f} | Mean={np.mean(fa):.6f}±{np.std(fa):.6f} | PR={average_precision_score(y, o):.6f} | LL={log_loss(y, o):.6f}", flush=True)
    print(f"Total runtime: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
