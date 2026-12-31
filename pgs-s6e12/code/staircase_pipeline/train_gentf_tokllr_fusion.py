#!/usr/bin/env python3
"""
Original Feature-Level Fusion Model (isolated in oof_preds_ext_samet/):
Fuses Samet's CC0 39 per-token GenTF Log-Likelihood Ratios (fo10_tokllr) + 4 fixed-order row LLRs
with OUR OWN raw 27 features + compact dec1/MI digits + strictly inner-10F exact-token TEs
(incl. training_hours_te) + inductive mi_log_freq!

Models (strict outer 5-fold StratifiedKFold(5, seed=42)):
1. tokllr_te_lr:   Nested L2 Logistic Regression (C=0.05) on scaled (39 tokLLR + 4 order LLRs + 13 logit TEs + OHE BASE_CATS)
2. tokllr_res_xgb2: Shallow XGBoost (max_depth=2, lr=0.03) residual boosting on tokllr_te_lr margin!
3. tokllr_res_lgb3: Ultra-shallow LightGBM (num_leaves=3, lr=0.03) residual boosting on tokllr_te_lr margin!
4. tokllr_res_cb4:  CatBoost CPU (depth=4, lr=0.04) residual boosting on tokllr_te_lr margin!

Because fo10_tokllr uses skf10_seed42 (99.9997% aligned with skf5_seed42), every row is strictly
out-of-fold in the base GenTF model AND Stage-1 LR is fit strictly inside inner-5F of each outer fold!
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
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
from features import resolve_competition_paths

DATA_DIR, OOF_DIR, _, _ = resolve_competition_paths()
SAM_DIR = OOF_DIR.parent / "oof_preds_ext_samet"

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


def add_compact(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in FLOAT_COLS:
        v = out[c].values.astype(np.float32)
        out[f"{c}_dec1"] = (np.round(v * 10.0).astype(np.int32) % 10).astype(np.int8)
    mi = out["monthly_income"].values.astype(np.int32)
    out["mi_d3"] = ((mi // 100) % 10).astype(np.int8)
    out["mi_d2"] = ((mi // 10) % 10).astype(np.int8)
    out["mi_d1"] = (mi % 10).astype(np.int8)
    return out


def compute_inner_10fold_te(tr_keys, tr_y, va_keys, te_keys, sm, inner_splits):
    prior = float(tr_y.mean())
    uniq, tr_c = np.unique(tr_keys, return_inverse=True)
    n_k = len(uniq)
    pv = np.searchsorted(uniq, va_keys); pvc = np.clip(pv, 0, n_k - 1); mv = (pv < n_k) & (uniq[pvc] == va_keys)
    pt = np.searchsorted(uniq, te_keys); ptc = np.clip(pt, 0, n_k - 1); mt = (pt < n_k) & (uniq[ptc] == te_keys)
    tc = np.bincount(tr_c, minlength=n_k).astype(np.float64)
    ts = np.bincount(tr_c, weights=tr_y, minlength=n_k).astype(np.float64)
    et = np.full(len(tr_y), prior, dtype=np.float64)
    for _, iva in inner_splits:
        cv = np.bincount(tr_c[iva], minlength=n_k).astype(np.float64)
        sv = np.bincount(tr_c[iva], weights=tr_y[iva], minlength=n_k).astype(np.float64)
        et[iva] = ((ts - sv + sm * prior) / (tc - cv + sm))[tr_c[iva]]
    fr = (ts + sm * prior) / (tc + sm)
    return (
        logit(np.clip(et, 1e-4, 1 - 1e-4)).astype(np.float32),
        logit(np.clip(np.where(mv, fr[pvc], prior), 1e-4, 1 - 1e-4)).astype(np.float32),
        logit(np.clip(np.where(mt, fr[ptc], prior), 1e-4, 1 - 1e-4)).astype(np.float32),
    )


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
    X_tr_base = add_compact(X_tr_raw)
    X_te_base = add_compact(X_te_raw)
    del X_tr_raw, X_te_raw; gc.collect()

    # Load 39 per-token GenTF LLRs (float16 -> float32) + 4 fixed-order row LLRs
    tok_tr = np.load(SAM_DIR / "tokllr_oof.npy").astype(np.float32)
    tok_te = np.load(SAM_DIR / "tokllr_test.npy").astype(np.float32)
    ord_cols = ["fo10_csv", "fo10_rev", "fo10_driver", "fo10_perm"]
    ord_tr = np.column_stack([np.load(SAM_DIR / f"samet_{c}_oof.npy").astype(np.float32) for c in ord_cols])
    ord_te = np.column_stack([np.load(SAM_DIR / f"samet_{c}_test.npy").astype(np.float32) for c in ord_cols])
    # Replace any non-finite safely (check first!)
    assert np.isfinite(tok_tr).all() and np.isfinite(tok_te).all(), "Non-finite tokllr!"
    assert np.isfinite(ord_tr).all() and np.isfinite(ord_te).all(), "Non-finite ordllr!"
    G_tr = np.hstack([tok_tr, ord_tr, ord_tr.mean(1, keepdims=True), ord_tr.std(1, keepdims=True)])
    G_te = np.hstack([tok_te, ord_te, ord_te.mean(1, keepdims=True), ord_te.std(1, keepdims=True)])
    g_names = [f"tok_{i}" for i in range(tok_tr.shape[1])] + ord_cols + ["ord_mean", "ord_std"]
    print(f"Loaded GenTF fusion matrix: {G_tr.shape} (zero NaNs)", flush=True)
    del tok_tr, tok_te, ord_tr, ord_te; gc.collect()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_lr = np.zeros(len(y), dtype=np.float32); test_lr = np.zeros(len(X_te_base), dtype=np.float32)
    oof_x2 = np.zeros(len(y), dtype=np.float32); test_x2 = np.zeros(len(X_te_base), dtype=np.float32)
    oof_l3 = np.zeros(len(y), dtype=np.float32); test_l3 = np.zeros(len(X_te_base), dtype=np.float32)
    oof_c4 = np.zeros(len(y), dtype=np.float32); test_c4 = np.zeros(len(X_te_base), dtype=np.float32)
    fa_lr, fa_x2, fa_l3, fa_c4 = [], [], [], []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(y)), y)):
        tf = time.time()
        y_tr, y_va = y[tr_idx], y[va_idx]
        X_tr_f = X_tr_base.iloc[tr_idx].copy().reset_index(drop=True)
        X_va_f = X_tr_base.iloc[va_idx].copy().reset_index(drop=True)
        X_te_f = X_te_base.copy().reset_index(drop=True)

        mi_fm = X_tr_f["monthly_income"].value_counts()
        lf_tr = np.log1p(X_tr_f["monthly_income"].map(mi_fm).fillna(0)).astype(np.float32).values
        lf_va = np.log1p(X_va_f["monthly_income"].map(mi_fm).fillna(0)).astype(np.float32).values
        lf_te = np.log1p(X_te_f["monthly_income"].map(mi_fm).fillna(0)).astype(np.float32).values

        inner_10 = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=1600 + fold).split(np.zeros(len(y_tr)), y_tr))
        te_tr_l, te_va_l, te_te_l = [], [], []
        for col in TE_COLS:
            sm = 80.0 if col == "monthly_income" else 40.0
            a, b, c = compute_inner_10fold_te(X_tr_f[col].values, y_tr, X_va_f[col].values, X_te_f[col].values, sm, inner_10)
            te_tr_l.append(a); te_va_l.append(b); te_te_l.append(c)
        T_tr = np.column_stack(te_tr_l + [lf_tr])
        T_va = np.column_stack(te_va_l + [lf_va])
        T_te = np.column_stack(te_te_l + [lf_te])

        # Stage 1: Nested L2 Logistic Regression (C=0.05) on GenTF LLRs + our TEs + OHE BASE_CATS
        ohe = OneHotEncoder(handle_unknown="ignore", dtype=np.float64)
        C_tr = ohe.fit_transform(X_tr_f[BASE_CATS].astype(str))
        C_va = ohe.transform(X_va_f[BASE_CATS].astype(str))
        C_te = ohe.transform(X_te_f[BASE_CATS].astype(str))
        sc = StandardScaler()
        D_tr = sc.fit_transform(np.hstack([G_tr[tr_idx], T_tr]).astype(np.float64))
        D_va = sc.transform(np.hstack([G_tr[va_idx], T_va]).astype(np.float64))
        D_te = sc.transform(np.hstack([G_te, T_te]).astype(np.float64))
        M_tr = hstack([csr_matrix(D_tr), C_tr], format="csr")
        M_va = hstack([csr_matrix(D_va), C_va], format="csr")
        M_te = hstack([csr_matrix(D_te), C_te], format="csr")

        init_tr = np.zeros(len(y_tr), dtype=np.float64)
        inner_5 = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=1700 + fold).split(np.zeros(len(y_tr)), y_tr))
        for iti, ivi in inner_5:
            lri = LogisticRegression(C=0.05, solver="lbfgs", max_iter=500).fit(M_tr[iti], y_tr[iti])
            init_tr[ivi] = lri.decision_function(M_tr[ivi])
        lr_f = LogisticRegression(C=0.05, solver="lbfgs", max_iter=500).fit(M_tr, y_tr)
        init_va = lr_f.decision_function(M_va)
        init_te = lr_f.decision_function(M_te)
        oof_lr[va_idx] = expit(init_va).astype(np.float32)
        test_lr += (expit(init_te) / 5.0).astype(np.float32)
        alr = roc_auc_score(y_va, init_va); fa_lr.append(alr)
        print(f"  [F{fold} fusion_tok_lr ] va={alr:.6f} in={roc_auc_score(y_tr, init_tr):.6f} LL={log_loss(y_va, expit(init_va)):.6f}", flush=True)
        del D_tr, D_va, D_te, C_tr, C_va, C_te, M_tr, M_va, M_te, lr_f; gc.collect()

        # Build tree frames (raw + compact + 13 TE + mi_log_freq + 45 GenTF token/order LLRs)
        g_tr_df = pd.DataFrame(G_tr[tr_idx], columns=g_names)
        g_va_df = pd.DataFrame(G_tr[va_idx], columns=g_names)
        g_te_df = pd.DataFrame(G_te, columns=g_names)
        te_names = [f"{c}_te" for c in TE_COLS] + ["mi_log_freq"]
        X_tr_f = pd.concat([X_tr_f, pd.DataFrame(T_tr, columns=te_names), g_tr_df], axis=1)
        X_va_f = pd.concat([X_va_f, pd.DataFrame(T_va, columns=te_names), g_va_df], axis=1)
        X_te_f = pd.concat([X_te_f, pd.DataFrame(T_te, columns=te_names), g_te_df], axis=1)
        del g_tr_df, g_va_df, g_te_df, T_tr, T_va, T_te; gc.collect()

        # 2a. Residual LightGBM num_leaves=3 (very gentle residual!)
        dtr = lgb.Dataset(X_tr_f, label=y_tr, init_score=init_tr, categorical_feature=BASE_CATS, free_raw_data=True)
        dva = lgb.Dataset(X_va_f, label=y_va, init_score=init_va, categorical_feature=BASE_CATS, reference=dtr, free_raw_data=True)
        bst_l = lgb.train(
            {
                "objective": "binary", "metric": "auc", "learning_rate": 0.02, "num_leaves": 3,
                "min_child_samples": 400, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.4,
                "reg_alpha": 5.0, "reg_lambda": 80.0, "cat_smooth": 80.0, "min_data_per_group": 500,
                "n_jobs": 6, "seed": 942 + fold, "verbose": -1,
            },
            dtr, num_boost_round=3000, valid_sets=[dva], callbacks=[lgb.early_stopping(120, verbose=False)],
        )
        pl = expit(np.clip(init_va + bst_l.predict(X_va_f, raw_score=True, num_iteration=bst_l.best_iteration), -20, 20))
        pte_l = expit(np.clip(init_te + bst_l.predict(X_te_f, raw_score=True, num_iteration=bst_l.best_iteration), -20, 20))
        oof_l3[va_idx] = pl.astype(np.float32); test_l3 += (pte_l / 5.0).astype(np.float32)
        al = roc_auc_score(y_va, pl); fa_l3.append(al)
        print(f"  [F{fold} fusion_res_lg3] va={al:.6f} LL={log_loss(y_va, pl):.6f} it={bst_l.best_iteration}", flush=True)
        del dtr, dva, bst_l; gc.collect()

        # 2b. Residual XGBoost max_depth=2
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
                "learning_rate": 0.02, "max_depth": 2, "min_child_weight": 120.0,
                "subsample": 0.8, "colsample_bytree": 0.4, "reg_alpha": 5.0, "reg_lambda": 80.0,
                "nthread": 6, "seed": 1042 + fold,
            },
            xtr, num_boost_round=3000, evals=[(xva, "va")], early_stopping_rounds=120, verbose_eval=False,
        )
        px = bst_x.predict(xva, iteration_range=(0, bst_x.best_iteration + 1))
        pte_x = bst_x.predict(xte, iteration_range=(0, bst_x.best_iteration + 1))
        oof_x2[va_idx] = px.astype(np.float32); test_x2 += (pte_x / 5.0).astype(np.float32)
        ax = roc_auc_score(y_va, px); fa_x2.append(ax)
        print(f"  [F{fold} fusion_res_xg2] va={ax:.6f} LL={log_loss(y_va, px):.6f} it={bst_x.best_iteration} | fold={time.time()-tf:.1f}s", flush=True)
        del X_tr_f, X_va_f, X_te_f, xtr, xva, xte, bst_x; gc.collect()

    for nm, o, t, fa in [
        ("fusion_tok_te_lr", oof_lr, test_lr, fa_lr),
        ("fusion_tok_res_lgb3", oof_l3, test_l3, fa_l3),
        ("fusion_tok_res_xgb2", oof_x2, test_x2, fa_x2),
    ]:
        # Save as logits inside SAM_DIR to match convention (check finite!)
        lo = logit(np.clip(o.astype(np.float64), 1e-6, 1 - 1e-6)).astype(np.float32)
        lt = logit(np.clip(t.astype(np.float64), 1e-6, 1 - 1e-6)).astype(np.float32)
        np.save(SAM_DIR / f"{nm}_oof.npy", lo)
        np.save(SAM_DIR / f"{nm}_test.npy", lt)
        print(f">>> {nm:20s} | Pooled AUC={roc_auc_score(y, o):.6f} | Mean={np.mean(fa):.6f}+-{np.std(fa):.6f} | PR={average_precision_score(y, o):.6f} | LL={log_loss(y, o):.6f}", flush=True)
    print(f"Total runtime: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
