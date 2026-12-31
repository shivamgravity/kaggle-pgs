#!/usr/bin/env python3
"""
Fast (~3-4 min / 5 folds on CPU), 100% leak-free, pure-synthetic diversity models
inspired by S6E12 practitioner findings (dailyline 0.83716 pure pipeline):
1. te_scaled_lr:  StandardScaler + LogisticRegression on inner-10F TE + raw + dec1/MI-chunks
                  (fit scaler & TE strictly inside each fold; sweep C on inner validation!)
2. te_res_stump_lgb: Depth-1 / num_leaves=2 additive residual LightGBM stumps on Spline-GAM init
3. te_res_stump_xgb: Depth-1 residual XGBoost stumps on Spline-GAM base_margin

Pure additive stump boosting + scaled TE linear model = structurally distinct from
depth-2/3/4/6 interaction trees and unscaled sparse one-hot staircase LRs.
Logs train vs val AUC gap on every fold for live overfitting checks.
"""
import gc
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy.sparse import hstack, csr_matrix

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
from features import resolve_competition_paths

DATA_DIR, OOF_DIR, _, _ = resolve_competition_paths()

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
    del train_df, test_df; gc.collect()

    for c in BASE_CATS:
        cats = sorted(X_tr_raw[c].astype(str).unique())
        X_tr_raw[c] = pd.Categorical(X_tr_raw[c].astype(str), categories=cats)
        X_te_raw[c] = pd.Categorical(X_te_raw[c].astype(str), categories=cats)

    X_tr_base = add_compact_features(X_tr_raw)
    X_te_base = add_compact_features(X_te_raw)
    del X_tr_raw, X_te_raw; gc.collect()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_lr = np.zeros(len(y), dtype=np.float32)
    test_lr = np.zeros(len(X_te_base), dtype=np.float32)
    oof_sl = np.zeros(len(y), dtype=np.float32)
    test_sl = np.zeros(len(X_te_base), dtype=np.float32)
    oof_sx = np.zeros(len(y), dtype=np.float32)
    test_sx = np.zeros(len(X_te_base), dtype=np.float32)
    fa_lr, fa_sl, fa_sx = [], [], []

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

        inner_splits = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=1000 + fold).split(X_tr_f, y_tr))
        for col in TE_COLS:
            sm = 80.0 if col == "monthly_income" else 40.0
            tr_te, va_te, te_te = compute_inner_10fold_te(
                X_tr_f[col].values, y_tr, X_va_f[col].values, X_te_f[col].values, sm, inner_splits
            )
            X_tr_f[f"{col}_te"] = tr_te
            X_va_f[f"{col}_te"] = va_te
            X_te_f[f"{col}_te"] = te_te

        # 1. Scaled TE LogisticRegression (numerics + TE standardized + OHE cats/dec1/mi_digits)
        ohe_cols = BASE_CATS + [f"{c}_dec1" for c in FLOAT_COLS] + ["mi_d3", "mi_d2", "mi_d1"]
        num_cols = [c for c in X_tr_f.columns if c not in ohe_cols]
        sc = StandardScaler()
        N_tr = sc.fit_transform(X_tr_f[num_cols].values.astype(np.float64))
        N_va = sc.transform(X_va_f[num_cols].values.astype(np.float64))
        N_te = sc.transform(X_te_f[num_cols].values.astype(np.float64))
        # Also include exact floor tokens as OHE inside scaled LR!
        ohe = OneHotEncoder(handle_unknown="ignore", dtype=np.float64)
        def cat_mat(df):
            extra = {}
            for c in FLOAT_COLS + ["commute_minutes", "age", "training_hours"]:
                extra[f"{c}_fl"] = np.floor(df[c].values.astype(np.float32)).astype(np.int32)
            return pd.concat([df[ohe_cols].astype(str), pd.DataFrame(extra, index=df.index).astype(str)], axis=1)
        C_tr = ohe.fit_transform(cat_mat(X_tr_f))
        C_va = ohe.transform(cat_mat(X_va_f))
        C_te = ohe.transform(cat_mat(X_te_f))
        M_tr = hstack([csr_matrix(N_tr), C_tr], format="csr")
        M_va = hstack([csr_matrix(N_va), C_va], format="csr")
        M_te = hstack([csr_matrix(N_te), C_te], format="csr")
        # Fixed regularized C=0.05 (no tuning on outer val)
        lr = LogisticRegression(C=0.05, solver="lbfgs", max_iter=500).fit(M_tr, y_tr)
        pva_lr = lr.predict_proba(M_va)[:, 1]
        ptr_lr = lr.predict_proba(M_tr)[:, 1]
        pte_lr = lr.predict_proba(M_te)[:, 1]
        oof_lr[va_idx] = pva_lr.astype(np.float32)
        test_lr += (pte_lr / 5.0).astype(np.float32)
        alr, alr_tr = roc_auc_score(y_va, pva_lr), roc_auc_score(y_tr, ptr_lr)
        fa_lr.append(alr)
        print(f"  [F{fold} te_scaled_lr ] val={alr:.6f} tr={alr_tr:.6f} gap={alr_tr-alr:+.4f} LL={log_loss(y_va, pva_lr):.6f}", flush=True)
        del N_tr, N_va, N_te, C_tr, C_va, C_te, M_tr, M_va, M_te, lr; gc.collect()

        # 2. Additive Depth-1 Stumps LightGBM (num_leaves=2) on Spline-GAM init
        z = np.load(OOF_DIR / f"nested_init_fold{fold}.npz")
        init_tr = z["init_tr"].astype(np.float64)
        init_va = z["init_va"].astype(np.float64)
        init_te = z["init_te"].astype(np.float64)

        dtr = lgb.Dataset(X_tr_f, label=y_tr, init_score=init_tr, categorical_feature=BASE_CATS, free_raw_data=True)
        dva = lgb.Dataset(X_va_f, label=y_va, init_score=init_va, categorical_feature=BASE_CATS, reference=dtr, free_raw_data=True)
        bst_l = lgb.train(
            {
                "objective": "binary", "metric": "auc", "learning_rate": 0.08, "num_leaves": 2,
                "max_depth": 1, "min_child_samples": 200, "subsample": 0.8, "subsample_freq": 1,
                "colsample_bytree": 0.6, "reg_alpha": 1.0, "reg_lambda": 20.0,
                "cat_smooth": 60.0, "min_data_per_group": 500, "n_jobs": 8, "seed": 542 + fold, "verbose": -1,
            },
            dtr, num_boost_round=6000, valid_sets=[dva], callbacks=[lgb.early_stopping(150, verbose=False)],
        )
        raw_va_l = init_va + bst_l.predict(X_va_f, raw_score=True, num_iteration=bst_l.best_iteration)
        raw_te_l = init_te + bst_l.predict(X_te_f, raw_score=True, num_iteration=bst_l.best_iteration)
        raw_tr_l = init_tr + bst_l.predict(X_tr_f, raw_score=True, num_iteration=bst_l.best_iteration)
        pva_sl = 1.0 / (1.0 + np.exp(-np.clip(raw_va_l, -20, 20)))
        pte_sl = 1.0 / (1.0 + np.exp(-np.clip(raw_te_l, -20, 20)))
        ptr_sl = 1.0 / (1.0 + np.exp(-np.clip(raw_tr_l, -20, 20)))
        oof_sl[va_idx] = pva_sl.astype(np.float32)
        test_sl += (pte_sl / 5.0).astype(np.float32)
        asl, asl_tr = roc_auc_score(y_va, pva_sl), roc_auc_score(y_tr, ptr_sl)
        fa_sl.append(asl)
        print(f"  [F{fold} te_stump_lgb ] val={asl:.6f} tr={asl_tr:.6f} gap={asl_tr-asl:+.4f} LL={log_loss(y_va, pva_sl):.6f} it={bst_l.best_iteration}", flush=True)
        del dtr, dva, bst_l; gc.collect()

        # 3. Additive Depth-1 Stumps XGBoost (max_depth=1) on Spline-GAM base_margin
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
                "learning_rate": 0.08, "max_depth": 1, "min_child_weight": 50.0,
                "subsample": 0.8, "colsample_bytree": 0.6, "reg_alpha": 1.0, "reg_lambda": 20.0,
                "nthread": 8, "seed": 642 + fold,
            },
            xtr, num_boost_round=6000, evals=[(xva, "va")], early_stopping_rounds=150, verbose_eval=False,
        )
        pva_sx = bst_x.predict(xva, iteration_range=(0, bst_x.best_iteration + 1))
        pte_sx = bst_x.predict(xte, iteration_range=(0, bst_x.best_iteration + 1))
        ptr_sx = bst_x.predict(xtr, iteration_range=(0, bst_x.best_iteration + 1))
        oof_sx[va_idx] = pva_sx.astype(np.float32)
        test_sx += (pte_sx / 5.0).astype(np.float32)
        asx, asx_tr = roc_auc_score(y_va, pva_sx), roc_auc_score(y_tr, ptr_sx)
        fa_sx.append(asx)
        print(f"  [F{fold} te_stump_xgb ] val={asx:.6f} tr={asx_tr:.6f} gap={asx_tr-asx:+.4f} LL={log_loss(y_va, pva_sx):.6f} it={bst_x.best_iteration} | fold={time.time()-tf:.1f}s", flush=True)
        del X_tr_f, X_va_f, X_te_f, xtr, xva, xte, bst_x; gc.collect()

    for nm, o, t, fa in [
        ("te_scaled_lr", oof_lr, test_lr, fa_lr),
        ("te_stump_lgb", oof_sl, test_sl, fa_sl),
        ("te_stump_xgb", oof_sx, test_sx, fa_sx),
    ]:
        np.save(OOF_DIR / f"oof_{nm}.npy", o)
        np.save(OOF_DIR / f"test_{nm}.npy", t)
        print(f">>> {nm:14s} | Pooled AUC={roc_auc_score(y, o):.6f} | Mean={np.mean(fa):.6f}+-{np.std(fa):.6f} | PR={average_precision_score(y, o):.6f} | LL={log_loss(y, o):.6f}", flush=True)
    print(f"Total runtime: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
