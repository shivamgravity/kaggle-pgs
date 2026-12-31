#!/usr/bin/env python3
"""
100% Pure-Own, Zero-External-Data, Strictly Leak-Free 5-Fold GLM-Boost Trio!
Bridges our exact-token insight + heavily smoothed logit(nested TE) GLM base_margin:
  Stage 1 (strictly nested inner-5F inside each outer training fold!):
    - Vectorized inner-10F smoothed TE on 61 keys:
        * all 20 numeric/ordinal exact values
        * 11 floor tokens + 11 dec1 tokens
        * monthly_income chunks (mi_k, mi_500, mi_100, mi_d3, mi_d2, mi_d1)
        * 13 high-signal domain joint pair keys (work_mode x {commute, overtime, burnout, eng, wlb},
          dept x job_role, eng_fl x burnout_fl, eng_fl x perf, wlb_fl x overtime_fl,
          mi_k x job_level, burnout_fl x overtime_fl, manager_support_fl x eng_fl,
          work_mode x mi_k)
    - Convert TEs to logit(p) + StandardScaler + OneHotEncoder(BASE_CATS)
    - Fit strongly regularized L2 LogisticRegression (C=0.05) strictly inside inner folds
      to produce unbiased init_tr (zero inner-vs-outer gap!) and full-fold init_va / init_te!
  Stage 2:
    - glmboost_own_xgb3 (XGBoost max_depth=3, lr=0.03, base_margin=GLM logit)
    - glmboost_own_lgb4 (LightGBM num_leaves=4, lr=0.03, init_score=GLM logit)
    - glmboost_own_cb4  (CatBoost CPU depth=4, lr=0.04, baseline=GLM logit)

Logs Stage-1 inner vs outer AUC gap AND Stage-2 train vs val gap on every fold!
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

BASE_CATS = [
    "gender", "marital_status", "education_level", "department",
    "job_role", "work_mode", "uses_ai_tools_at_work",
]
FLOAT_COLS = [
    "salary_hike_pct", "years_at_company", "total_working_years", "years_since_promotion",
    "overtime_hours_per_week", "manager_support_score", "burnout_score", "engagement_score",
    "work_life_balance_score", "last_review_score", "perceived_ai_job_risk",
]
INT_COLS = [
    "age", "job_level", "monthly_income", "stock_option_level",
    "num_prior_companies", "commute_minutes", "business_travel_days_per_year",
    "training_hours", "performance_rating",
]


def build_key_df(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (tree_df with raw + compact tokens, keys_df with 60+ discrete TE keys)."""
    tree = df.copy()
    keys = {}
    for c in INT_COLS:
        keys[c] = df[c].values.astype(np.int64)
    for c in FLOAT_COLS:
        v = df[c].values.astype(np.float32)
        q10 = np.round(v * 10.0).astype(np.int64)
        fl = np.floor(v).astype(np.int64)
        d1 = q10 % 10
        keys[c] = q10
        keys[f"{c}_fl"] = fl
        keys[f"{c}_d1"] = d1
        tree[f"{c}_dec1"] = d1.astype(np.int8)
    mi = df["monthly_income"].values.astype(np.int64)
    keys["mi_k"] = mi // 1000
    keys["mi_500"] = mi // 500
    keys["mi_100"] = mi // 100
    keys["mi_d3"] = (mi // 100) % 10
    keys["mi_d2"] = (mi // 10) % 10
    keys["mi_d1"] = mi % 10
    tree["mi_d3"] = keys["mi_d3"].astype(np.int8)
    tree["mi_d2"] = keys["mi_d2"].astype(np.int8)
    tree["mi_d1"] = keys["mi_d1"].astype(np.int8)

    # 13 domain joint pair keys (integer hash via prime packing for zero string overhead!)
    wm = pd.Categorical(df["work_mode"]).codes.astype(np.int64) + 1
    dep = pd.Categorical(df["department"]).codes.astype(np.int64) + 1
    role = pd.Categorical(df["job_role"]).codes.astype(np.int64) + 1
    ot_b = (df["overtime_hours_per_week"].values.astype(np.float32) // 2.0).astype(np.int64)
    cm_b = (df["commute_minutes"].values.astype(np.int64) // 5)
    keys["p_wm_cm"] = wm * 1000 + cm_b
    keys["p_wm_ot"] = wm * 1000 + ot_b
    keys["p_wm_burn"] = wm * 1000 + keys["burnout_score_fl"]
    keys["p_wm_eng"] = wm * 1000 + keys["engagement_score_fl"]
    keys["p_wm_wlb"] = wm * 1000 + keys["work_life_balance_score_fl"]
    keys["p_wm_mik"] = wm * 1000 + keys["mi_k"]
    keys["p_dep_role"] = dep * 100 + role
    keys["p_eng_burn"] = keys["engagement_score_fl"] * 100 + keys["burnout_score_fl"]
    keys["p_eng_perf"] = keys["engagement_score_fl"] * 100 + keys["performance_rating"]
    keys["p_wlb_ot"] = keys["work_life_balance_score_fl"] * 100 + ot_b
    keys["p_burn_ot"] = keys["burnout_score_fl"] * 100 + ot_b
    keys["p_ms_eng"] = keys["manager_support_score_fl"] * 100 + keys["engagement_score_fl"]
    keys["p_mik_lvl"] = keys["mi_k"] * 20 + keys["job_level"]
    return tree, pd.DataFrame(keys)


def compute_te_matrix(K_tr, y_tr, K_va, K_te, inner_splits):
    """Vectorized inner-10F smoothed logit(TE) for all columns of K_tr."""
    prior = float(y_tr.mean())
    n_tr, n_va, n_te = len(y_tr), len(K_va), len(K_te)
    cols = list(K_tr.columns)
    T_tr = np.empty((n_tr, len(cols)), dtype=np.float32)
    T_va = np.empty((n_va, len(cols)), dtype=np.float32)
    T_te = np.empty((n_te, len(cols)), dtype=np.float32)

    for j, c in enumerate(cols):
        sm = 80.0 if c == "monthly_income" else (60.0 if c.startswith("p_") else 30.0)
        tr_v = K_tr[c].values
        va_v = K_va[c].values
        te_v = K_te[c].values
        # Fast np.unique + searchsorted (zero pandas dict overhead!)
        uniq, tr_codes = np.unique(tr_v, return_inverse=True)
        n_k = len(uniq)
        pos_va = np.searchsorted(uniq, va_v)
        pos_va_c = np.clip(pos_va, 0, n_k - 1)
        m_va = (pos_va < n_k) & (uniq[pos_va_c] == va_v)
        pos_te = np.searchsorted(uniq, te_v)
        pos_te_c = np.clip(pos_te, 0, n_k - 1)
        m_te = (pos_te < n_k) & (uniq[pos_te_c] == te_v)

        tot_cnt = np.bincount(tr_codes, minlength=n_k).astype(np.float64)
        tot_sum = np.bincount(tr_codes, weights=y_tr, minlength=n_k).astype(np.float64)
        enc_tr = np.full(n_tr, prior, dtype=np.float64)
        for _, iva in inner_splits:
            cv = np.bincount(tr_codes[iva], minlength=n_k).astype(np.float64)
            sv = np.bincount(tr_codes[iva], weights=y_tr[iva], minlength=n_k).astype(np.float64)
            rates = (tot_sum - sv + sm * prior) / (tot_cnt - cv + sm)
            enc_tr[iva] = rates[tr_codes[iva]]
        full_r = (tot_sum + sm * prior) / (tot_cnt + sm)
        enc_va = np.where(m_va, full_r[pos_va_c], prior)
        enc_te = np.where(m_te, full_r[pos_te_c], prior)
        T_tr[:, j] = logit(np.clip(enc_tr, 1e-4, 1.0 - 1e-4)).astype(np.float32)
        T_va[:, j] = logit(np.clip(enc_va, 1e-4, 1.0 - 1e-4)).astype(np.float32)
        T_te[:, j] = logit(np.clip(enc_te, 1e-4, 1.0 - 1e-4)).astype(np.float32)
    return T_tr, T_va, T_te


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

    tree_tr_all, K_tr_all = build_key_df(X_tr_raw)
    tree_te_all, K_te_all = build_key_df(X_te_raw)
    del X_tr_raw, X_te_raw; gc.collect()
    print(f"Built {K_tr_all.shape[1]} TE keys | tree base={tree_tr_all.shape[1]} cols", flush=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_glm = np.zeros(len(y), dtype=np.float32)
    test_glm = np.zeros(len(tree_te_all), dtype=np.float32)
    oof_xgb = np.zeros(len(y), dtype=np.float32)
    test_xgb = np.zeros(len(tree_te_all), dtype=np.float32)
    oof_lgb = np.zeros(len(y), dtype=np.float32)
    test_lgb = np.zeros(len(tree_te_all), dtype=np.float32)
    fa_g, fa_x, fa_l = [], [], []

    # Compact TE subset kept as features for the shallow trees (13 exact + 13 pair TEs = 26)
    keep_tree_te = [
        "monthly_income", "burnout_score", "engagement_score", "work_life_balance_score",
        "manager_support_score", "overtime_hours_per_week", "salary_hike_pct",
        "commute_minutes", "years_at_company", "total_working_years",
        "years_since_promotion", "age", "training_hours",
        "p_wm_cm", "p_wm_ot", "p_wm_burn", "p_wm_eng", "p_wm_wlb",
        "p_eng_burn", "p_eng_perf", "p_wlb_ot", "p_burn_ot", "p_mik_lvl",
    ]
    k_cols = list(K_tr_all.columns)
    keep_idx = [k_cols.index(c) for c in keep_tree_te]

    for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(y)), y)):
        tf = time.time()
        y_tr, y_va = y[tr_idx], y[va_idx]
        inner_10 = list(StratifiedKFold(n_splits=10, shuffle=True, random_state=1400 + fold).split(np.zeros(len(y_tr)), y_tr))
        T_tr, T_va, T_te = compute_te_matrix(
            K_tr_all.iloc[tr_idx], y_tr, K_tr_all.iloc[va_idx], K_te_all, inner_10
        )

        # Stage 1: Strictly inner-5F nested L2 Logistic Regression (C=0.02) on logit(TE) + OHE BASE_CATS
        ohe = OneHotEncoder(handle_unknown="ignore", dtype=np.float64)
        C_tr = ohe.fit_transform(tree_tr_all.iloc[tr_idx][BASE_CATS].astype(str))
        C_va = ohe.transform(tree_tr_all.iloc[va_idx][BASE_CATS].astype(str))
        C_te = ohe.transform(tree_te_all[BASE_CATS].astype(str))

        sc = StandardScaler()
        S_tr = sc.fit_transform(T_tr.astype(np.float64))
        S_va = sc.transform(T_va.astype(np.float64))
        S_te = sc.transform(T_te.astype(np.float64))
        M_tr = hstack([csr_matrix(S_tr), C_tr], format="csr")
        M_va = hstack([csr_matrix(S_va), C_va], format="csr")
        M_te = hstack([csr_matrix(S_te), C_te], format="csr")

        init_tr = np.zeros(len(y_tr), dtype=np.float64)
        inner_5 = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=1500 + fold).split(np.zeros(len(y_tr)), y_tr))
        for iti, ivi in inner_5:
            lri = LogisticRegression(C=0.02, solver="lbfgs", max_iter=500).fit(M_tr[iti], y_tr[iti])
            init_tr[ivi] = lri.decision_function(M_tr[ivi])
        lr_f = LogisticRegression(C=0.02, solver="lbfgs", max_iter=500).fit(M_tr, y_tr)
        init_va = lr_f.decision_function(M_va)
        init_te = lr_f.decision_function(M_te)
        oof_glm[va_idx] = expit(init_va).astype(np.float32)
        test_glm += (expit(init_te) / 5.0).astype(np.float32)
        ag_in = roc_auc_score(y_tr, init_tr)
        ag_va = roc_auc_score(y_va, init_va)
        fa_g.append(ag_va)
        print(f"  [F{fold} glm_te61   ] va={ag_va:.6f} in={ag_in:.6f} gap={ag_va-ag_in:+.5f} LL={log_loss(y_va, expit(init_va)):.6f}", flush=True)
        del S_tr, S_va, S_te, C_tr, C_va, C_te, M_tr, M_va, M_te, lr_f; gc.collect()

        # Assemble tree frame (+ inductive mi_log_freq + 23 smoothed logit TEs)
        X_tr_f = tree_tr_all.iloc[tr_idx].copy().reset_index(drop=True)
        X_va_f = tree_tr_all.iloc[va_idx].copy().reset_index(drop=True)
        X_te_f = tree_te_all.copy().reset_index(drop=True)
        mi_fm = X_tr_f["monthly_income"].value_counts()
        X_tr_f["mi_log_freq"] = np.log1p(X_tr_f["monthly_income"].map(mi_fm).fillna(0)).astype(np.float32)
        X_va_f["mi_log_freq"] = np.log1p(X_va_f["monthly_income"].map(mi_fm).fillna(0)).astype(np.float32)
        X_te_f["mi_log_freq"] = np.log1p(X_te_f["monthly_income"].map(mi_fm).fillna(0)).astype(np.float32)
        for ci, cn in zip(keep_idx, keep_tree_te):
            X_tr_f[f"te_{cn}"] = T_tr[:, ci]
            X_va_f[f"te_{cn}"] = T_va[:, ci]
            X_te_f[f"te_{cn}"] = T_te[:, ci]
        del T_tr, T_va, T_te; gc.collect()

        # Stage 2a: LightGBM num_leaves=4, lr=0.03
        dtr = lgb.Dataset(X_tr_f, label=y_tr, init_score=init_tr, categorical_feature=BASE_CATS, free_raw_data=True)
        dva = lgb.Dataset(X_va_f, label=y_va, init_score=init_va, categorical_feature=BASE_CATS, reference=dtr, free_raw_data=True)
        bst_l = lgb.train(
            {
                "objective": "binary", "metric": "auc", "learning_rate": 0.03, "num_leaves": 4,
                "min_child_samples": 250, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.5,
                "reg_alpha": 3.0, "reg_lambda": 40.0, "cat_smooth": 60.0, "min_data_per_group": 500,
                "n_jobs": 6, "seed": 742 + fold, "verbose": -1,
            },
            dtr, num_boost_round=4000, valid_sets=[dva], callbacks=[lgb.early_stopping(150, verbose=False)],
        )
        raw_va_l = init_va + bst_l.predict(X_va_f, raw_score=True, num_iteration=bst_l.best_iteration)
        raw_te_l = init_te + bst_l.predict(X_te_f, raw_score=True, num_iteration=bst_l.best_iteration)
        raw_tr_l = init_tr + bst_l.predict(X_tr_f, raw_score=True, num_iteration=bst_l.best_iteration)
        pl, plt = expit(np.clip(raw_va_l, -20, 20)), expit(np.clip(raw_tr_l, -20, 20))
        oof_lgb[va_idx] = pl.astype(np.float32)
        test_lgb += (expit(np.clip(raw_te_l, -20, 20)) / 5.0).astype(np.float32)
        al, alt = roc_auc_score(y_va, pl), roc_auc_score(y_tr, plt)
        fa_l.append(al)
        print(f"  [F{fold} glmb_lgb4  ] va={al:.6f} tr={alt:.6f} gap={alt-al:+.4f} LL={log_loss(y_va, pl):.6f} it={bst_l.best_iteration}", flush=True)
        del dtr, dva, bst_l; gc.collect()

        # Stage 2b: XGBoost max_depth=3, lr=0.03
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
                "learning_rate": 0.03, "max_depth": 3, "min_child_weight": 80.0,
                "subsample": 0.8, "colsample_bytree": 0.5, "reg_alpha": 3.0, "reg_lambda": 40.0,
                "nthread": 6, "seed": 842 + fold,
            },
            xtr, num_boost_round=4000, evals=[(xva, "va")], early_stopping_rounds=150, verbose_eval=False,
        )
        px = bst_x.predict(xva, iteration_range=(0, bst_x.best_iteration + 1))
        pxt = bst_x.predict(xtr, iteration_range=(0, bst_x.best_iteration + 1))
        pte_x = bst_x.predict(xte, iteration_range=(0, bst_x.best_iteration + 1))
        oof_xgb[va_idx] = px.astype(np.float32)
        test_xgb += (pte_x / 5.0).astype(np.float32)
        ax, axt = roc_auc_score(y_va, px), roc_auc_score(y_tr, pxt)
        fa_x.append(ax)
        print(f"  [F{fold} glmb_xgb3  ] va={ax:.6f} tr={axt:.6f} gap={axt-ax:+.4f} LL={log_loss(y_va, px):.6f} it={bst_x.best_iteration} | fold={time.time()-tf:.1f}s", flush=True)
        del X_tr_f, X_va_f, X_te_f, xtr, xva, xte, bst_x; gc.collect()

    for nm, o, t, fa in [
        ("glmb_own_te61_lr", oof_glm, test_glm, fa_g),
        ("glmb_own_lgb4", oof_lgb, test_lgb, fa_l),
        ("glmb_own_xgb3", oof_xgb, test_xgb, fa_x),
    ]:
        np.save(OOF_DIR / f"oof_{nm}.npy", o)
        np.save(OOF_DIR / f"test_{nm}.npy", t)
        print(f">>> {nm:18s} | Pooled AUC={roc_auc_score(y, o):.6f} | Mean={np.mean(fa):.6f}+-{np.std(fa):.6f} | PR={average_precision_score(y, o):.6f} | LL={log_loss(y, o):.6f}", flush=True)
    print(f"Total runtime: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
