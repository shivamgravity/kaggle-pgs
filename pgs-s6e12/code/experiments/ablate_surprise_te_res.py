#!/usr/bin/env python3
"""
Fast Fold 0 & 1 ablation: do strictly fold-internal latent arithmetic/surprise
residuals (predicting key continuous/score features from the OTHER features X only,
using Ridge fit strictly on X_tr_f!) improve our champion TE-Residual models?

NO TARGET LEAKAGE: residuals depend purely on X (fit on X_tr_f only, applied to va/te).
Also checks whether adding the features improves the nested blend with te_res_xgb2/lgb3!
"""
import gc
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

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
RESID_TARGETS = [
    "engagement_score", "work_life_balance_score", "burnout_score",
    "performance_rating", "monthly_income", "manager_support_score",
    "overtime_hours_per_week", "perceived_ai_job_risk",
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


def compute_inner_10fold_te(tr_keys, tr_y, va_keys, smoothing: float, inner_splits):
    prior = float(tr_y.mean())
    tr_enc = np.full(len(tr_y), prior, dtype=np.float32)
    s_tr = pd.Series(tr_keys)
    uniq = s_tr.value_counts().index
    idx_map = {k: i for i, k in enumerate(uniq)}
    n_k = len(uniq)
    tr_codes = s_tr.map(idx_map).values.astype(np.int32)
    va_codes = pd.Series(va_keys).map(idx_map).fillna(-1).values.astype(np.int32)
    tot_cnt = np.bincount(tr_codes, minlength=n_k).astype(np.float64)
    tot_sum = np.bincount(tr_codes, weights=tr_y, minlength=n_k).astype(np.float64)
    for _, iva in inner_splits:
        c_va = np.bincount(tr_codes[iva], minlength=n_k).astype(np.float64)
        s_va = np.bincount(tr_codes[iva], weights=tr_y[iva], minlength=n_k).astype(np.float64)
        rates = (tot_sum - s_va + smoothing * prior) / (tot_cnt - c_va + smoothing)
        tr_enc[iva] = rates[tr_codes[iva]].astype(np.float32)
    full_rates = (tot_sum + smoothing * prior) / (tot_cnt + smoothing)
    va_enc = np.where(va_codes >= 0, full_rates[np.maximum(va_codes, 0)], prior).astype(np.float32)
    return tr_enc, va_enc


def compute_latent_residuals(X_tr_raw, X_va_raw):
    """Strictly inductive X->X Ridge residuals (fit on X_tr_raw only!)."""
    oh_tr = pd.get_dummies(X_tr_raw, columns=BASE_CATS, dtype=np.float32)
    oh_va = pd.get_dummies(X_va_raw, columns=BASE_CATS, dtype=np.float32).reindex(columns=oh_tr.columns, fill_value=0.0)
    cols_all = list(oh_tr.columns)
    col_idx = {c: i for i, c in enumerate(cols_all)}
    A_tr = oh_tr.values.astype(np.float64)
    A_va = oh_va.values.astype(np.float64)
    sc = StandardScaler()
    A_tr_s = sc.fit_transform(A_tr)
    A_va_s = sc.transform(A_va)

    res_tr, res_va = {}, {}
    abs_sum_tr = np.zeros(len(X_tr_raw), dtype=np.float64)
    abs_sum_va = np.zeros(len(X_va_raw), dtype=np.float64)
    for tgt in RESID_TARGETS:
        ti = col_idx[tgt]
        mask = np.ones(len(cols_all), dtype=bool)
        mask[ti] = False
        m = Ridge(alpha=10.0).fit(A_tr_s[:, mask], A_tr[:, ti])
        r_tr = A_tr[:, ti] - m.predict(A_tr_s[:, mask])
        r_va = A_va[:, ti] - m.predict(A_va_s[:, mask])
        sd = r_tr.std() + 1e-8
        res_tr[f"lr_{tgt}"] = r_tr.astype(np.float32)
        res_va[f"lr_{tgt}"] = r_va.astype(np.float32)
        res_tr[f"lrabs_{tgt}"] = np.abs(r_tr).astype(np.float32)
        res_va[f"lrabs_{tgt}"] = np.abs(r_va).astype(np.float32)
        abs_sum_tr += (r_tr / sd) ** 2
        abs_sum_va += (r_va / sd) ** 2
    res_tr["lr_z2_sum"] = abs_sum_tr.astype(np.float32)
    res_va["lr_z2_sum"] = abs_sum_va.astype(np.float32)
    return pd.DataFrame(res_tr), pd.DataFrame(res_va)


def run_ablation():
    t0 = time.time()
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    y = (train_df["attrition"] == "Yes").astype(np.int32).values
    raw_cols = [c for c in train_df.columns if c not in ("id", "attrition")]
    X_raw_all = train_df[raw_cols].copy()
    del train_df; gc.collect()

    X_cat_all = X_raw_all.copy()
    for c in BASE_CATS:
        cats = sorted(X_cat_all[c].astype(str).unique())
        X_cat_all[c] = pd.Categorical(X_cat_all[c].astype(str), categories=cats)
    X_base_all = add_compact_features(X_cat_all)

    oof_x2_ref = np.load(OOF_DIR / "oof_te_res_xgb2.npy")
    oof_l3_ref = np.load(OOF_DIR / "oof_te_res_lgb3.npy")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_base_all, y)):
        if fold >= 2:
            break
        tf = time.time()
        y_tr, y_va = y[tr_idx], y[va_idx]
        X_tr_f = X_base_all.iloc[tr_idx].copy().reset_index(drop=True)
        X_va_f = X_base_all.iloc[va_idx].copy().reset_index(drop=True)
        mi_fmap = X_tr_f["monthly_income"].value_counts()
        X_tr_f["mi_log_freq"] = np.log1p(X_tr_f["monthly_income"].map(mi_fmap).fillna(0)).astype(np.float32)
        X_va_f["mi_log_freq"] = np.log1p(X_va_f["monthly_income"].map(mi_fmap).fillna(0)).astype(np.float32)

        inner_splits = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=1000 + fold).split(X_tr_f, y_tr))
        for col in TE_COLS:
            sm = 80.0 if col == "monthly_income" else 40.0
            tr_te, va_te = compute_inner_10fold_te(X_tr_f[col].values, y_tr, X_va_f[col].values, sm, inner_splits)
            X_tr_f[f"{col}_te"] = tr_te
            X_va_f[f"{col}_te"] = va_te

        # Compute latent residuals (strictly X_tr_raw -> Ridge -> X_va_raw)
        R_tr, R_va = compute_latent_residuals(X_raw_all.iloc[tr_idx].reset_index(drop=True), X_raw_all.iloc[va_idx].reset_index(drop=True))
        X_tr_aug = pd.concat([X_tr_f, R_tr], axis=1)
        X_va_aug = pd.concat([X_va_f, R_va], axis=1)

        z = np.load(OOF_DIR / f"nested_init_fold{fold}.npz")
        init_tr = z["init_tr"].astype(np.float64)
        init_va = z["init_va"].astype(np.float64)

        # Subset tests: (a) base, (b) +signed resid only, (c) +abs resid + z2_sum, (d) +all resid
        abs_cols = [c for c in R_tr.columns if c.startswith("lrabs_") or c == "lr_z2_sum"]
        sgn_cols = [c for c in R_tr.columns if c.startswith("lr_") and c != "lr_z2_sum"]

        print(f"\n=== FOLD {fold} | ref te_res_xgb2={roc_auc_score(y_va, oof_x2_ref[va_idx]):.6f} te_res_lgb3={roc_auc_score(y_va, oof_l3_ref[va_idx]):.6f} ===", flush=True)
        for tag, extra in [("base", []), ("+abs_z2", abs_cols), ("+signed", sgn_cols), ("+all_res", list(R_tr.columns))]:
            Xt = X_tr_f if not extra else pd.concat([X_tr_f, R_tr[extra]], axis=1)
            Xv = X_va_f if not extra else pd.concat([X_va_f, R_va[extra]], axis=1)
            # LGBM leaves=3
            dtr = lgb.Dataset(Xt, label=y_tr, init_score=init_tr, categorical_feature=BASE_CATS, free_raw_data=True)
            dva = lgb.Dataset(Xv, label=y_va, init_score=init_va, categorical_feature=BASE_CATS, reference=dtr, free_raw_data=True)
            bst_l = lgb.train(
                {
                    "objective": "binary", "metric": "auc", "learning_rate": 0.05, "num_leaves": 3,
                    "min_child_samples": 200, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.5,
                    "reg_alpha": 2.0, "reg_lambda": 25.0, "cat_smooth": 60.0, "min_data_per_group": 500,
                    "n_jobs": 8, "seed": 242 + fold, "verbose": -1,
                },
                dtr, num_boost_round=5000, valid_sets=[dva], callbacks=[lgb.early_stopping(150, verbose=False)],
            )
            pl = 1.0 / (1.0 + np.exp(-np.clip(init_va + bst_l.predict(Xv, raw_score=True, num_iteration=bst_l.best_iteration), -20, 20)))
            print(f"  [{tag:8s}] LGB3 AUC={roc_auc_score(y_va, pl):.6f} LL={log_loss(y_va, pl):.6f} it={bst_l.best_iteration}", flush=True)
            del dtr, dva, bst_l

            # XGB depth=2
            Xt_x, Xv_x = Xt.copy(), Xv.copy()
            for c in BASE_CATS:
                Xt_x[c] = Xt_x[c].cat.codes.astype(np.int32)
                Xv_x[c] = Xv_x[c].cat.codes.astype(np.int32)
            xtr = xgb.DMatrix(Xt_x, label=y_tr, base_margin=init_tr.astype(np.float32))
            xva = xgb.DMatrix(Xv_x, label=y_va, base_margin=init_va.astype(np.float32))
            bst_x = xgb.train(
                {
                    "objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist",
                    "learning_rate": 0.05, "max_depth": 2, "min_child_weight": 50.0,
                    "subsample": 0.8, "colsample_bytree": 0.5, "reg_alpha": 2.0, "reg_lambda": 30.0,
                    "nthread": 8, "seed": 442 + fold,
                },
                xtr, num_boost_round=5000, evals=[(xva, "va")], early_stopping_rounds=150, verbose_eval=False,
            )
            px = bst_x.predict(xva, iteration_range=(0, bst_x.best_iteration + 1))
            print(f"  [{tag:8s}] XGB2 AUC={roc_auc_score(y_va, px):.6f} LL={log_loss(y_va, px):.6f} it={bst_x.best_iteration}", flush=True)
            del Xt_x, Xv_x, xtr, xva, bst_x
        print(f"Fold {fold} took {time.time()-tf:.1f}s", flush=True)
    print(f"Total: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    run_ablation()
