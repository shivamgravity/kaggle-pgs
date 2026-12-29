#!/usr/bin/env python3
"""
100% Leak-Free, Strictly Convex Pairwise Staircase Logistic Regression (5-fold).

Combines:
- Exact-value tokens (26 cols excluding monthly_income) + floor + 1-decimal digits
- Monthly income chunks (mi_k, mi_h, mi_d3, mi_d2, mi_d1)
- 16 domain-motivated 2-way floor/categorical interaction tokens (min_frequency=15)
- Differential-L2 exact monthly_income tokens (min_frequency=2, scaled by mi_scale)

Zero tree overfitting, exact convex global optimum, runs all 5 folds in ~2 minutes.
Saves:
- oof_stair_pair_c003.npy / test_stair_pair_c003.npy  (C=0.003, mi_scale=1.8 -> peak solo)
- oof_stair_pair_c006.npy / test_stair_pair_c006.npy  (C=0.006, mi_scale=3.0 -> peak exact-mi blend)
"""

import gc
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder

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

PAIRS = [
    ("engagement_score_floor", "burnout_score_floor"),
    ("overtime_hours_per_week_floor", "work_life_balance_score_floor"),
    ("manager_support_score_floor", "engagement_score_floor"),
    ("burnout_score_floor", "work_mode"),
    ("engagement_score_floor", "work_mode"),
    ("manager_support_score_floor", "burnout_score_floor"),
    ("overtime_hours_per_week_floor", "burnout_score_floor"),
    ("work_life_balance_score_floor", "engagement_score_floor"),
    ("performance_rating", "salary_hike_pct_floor"),
    ("work_mode", "job_role"),
    ("job_level", "mi_k"),
    ("department", "work_mode"),
    ("perceived_ai_job_risk_floor", "uses_ai_tools_at_work"),
    ("stock_option_level", "job_level"),
    ("work_mode", "marital_status"),
    ("burnout_score_floor", "salary_hike_pct_floor"),
]


def build_frames(df: pd.DataFrame, base_cols: list[str]):
    tok = df[base_cols].astype(str).copy()
    for c in FLOAT_COLS:
        v = df[c].values
        tok[f"{c}_floor"] = np.floor(v).astype(np.int32).astype(str)
        tok[f"{c}_dec1"] = (np.round(v * 10.0).astype(np.int32) % 10).astype(str)
    mi = df["monthly_income"].values.astype(np.int32)
    tok["mi_k"] = (mi // 1000).astype(str)
    tok["mi_h"] = (mi // 100).astype(str)
    tok["mi_d3"] = ((mi // 100) % 10).astype(str)
    tok["mi_d2"] = ((mi // 10) % 10).astype(str)
    tok["mi_d1"] = (mi % 10).astype(str)
    pair_df = pd.DataFrame({f"{a}__x__{b}": tok[a] + "|" + tok[b] for a, b in PAIRS})
    mi_df = df[["monthly_income"]].astype(str)
    return tok, pair_df, mi_df


def main():
    t0 = time.time()
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    y = (train_df["attrition"] == "Yes").astype(np.int32).values
    base_cols = [c for c in train_df.columns if c not in ("id", "attrition", "monthly_income")]

    tr_tok, tr_pair, tr_mi = build_frames(train_df, base_cols)
    te_tok, te_pair, te_mi = build_frames(test_df, base_cols)
    del train_df, test_df
    gc.collect()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_a = np.zeros(len(y), dtype=np.float32)
    test_a = np.zeros(len(te_tok), dtype=np.float32)
    oof_b = np.zeros(len(y), dtype=np.float32)
    test_b = np.zeros(len(te_tok), dtype=np.float32)
    fa_a, fa_b = [], []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(tr_tok, y)):
        tf = time.time()
        ohe_b = OneHotEncoder(handle_unknown="ignore", min_frequency=3, dtype=np.float64)
        Xb_tr = ohe_b.fit_transform(tr_tok.iloc[tr_idx])
        Xb_va = ohe_b.transform(tr_tok.iloc[va_idx])
        Xb_te = ohe_b.transform(te_tok)

        ohe_p = OneHotEncoder(handle_unknown="ignore", min_frequency=15, dtype=np.float64)
        Xp_tr = ohe_p.fit_transform(tr_pair.iloc[tr_idx])
        Xp_va = ohe_p.transform(tr_pair.iloc[va_idx])
        Xp_te = ohe_p.transform(te_pair)

        ohe_m = OneHotEncoder(handle_unknown="ignore", min_frequency=2, dtype=np.float64)
        Xm_tr = ohe_m.fit_transform(tr_mi.iloc[tr_idx])
        Xm_va = ohe_m.transform(tr_mi.iloc[va_idx])
        Xm_te = ohe_m.transform(te_mi)

        # Config A: C=0.003, mi_scale=1.8 (peak solo, strong anti-overfit!)
        Xtr_a = sparse.hstack([Xb_tr, Xp_tr, Xm_tr * 1.8], format="csr")
        Xva_a = sparse.hstack([Xb_va, Xp_va, Xm_va * 1.8], format="csr")
        Xte_a = sparse.hstack([Xb_te, Xp_te, Xm_te * 1.8], format="csr")
        ma = LogisticRegression(C=0.003, solver="lbfgs", max_iter=300, tol=1e-4).fit(Xtr_a, y[tr_idx])
        pva_a = ma.predict_proba(Xva_a)[:, 1]
        pte_a = ma.predict_proba(Xte_a)[:, 1]
        oof_a[va_idx] = pva_a.astype(np.float32)
        test_a += (pte_a / skf.n_splits).astype(np.float32)
        aa = roc_auc_score(y[va_idx], pva_a)
        fa_a.append(aa)
        del Xtr_a, Xva_a, Xte_a, ma

        # Config B: C=0.006, mi_scale=3.0 (sharp rare exact_mi blend signal!)
        Xtr_b = sparse.hstack([Xb_tr, Xp_tr, Xm_tr * 3.0], format="csr")
        Xva_b = sparse.hstack([Xb_va, Xp_va, Xm_va * 3.0], format="csr")
        Xte_b = sparse.hstack([Xb_te, Xp_te, Xm_te * 3.0], format="csr")
        mb = LogisticRegression(C=0.006, solver="lbfgs", max_iter=300, tol=1e-4).fit(Xtr_b, y[tr_idx])
        pva_b = mb.predict_proba(Xva_b)[:, 1]
        pte_b = mb.predict_proba(Xte_b)[:, 1]
        oof_b[va_idx] = pva_b.astype(np.float32)
        test_b += (pte_b / skf.n_splits).astype(np.float32)
        ab = roc_auc_score(y[va_idx], pva_b)
        fa_b.append(ab)
        del Xtr_b, Xva_b, Xte_b, mb

        print(
            f"[Fold {fold}] cols={Xb_tr.shape[1]+Xp_tr.shape[1]+Xm_tr.shape[1]} | "
            f"c003={aa:.6f} (LL={log_loss(y[va_idx], pva_a):.6f}) | "
            f"c006={ab:.6f} (LL={log_loss(y[va_idx], pva_b):.6f}) ({time.time()-tf:.1f}s)",
            flush=True,
        )
        del Xb_tr, Xb_va, Xb_te, Xp_tr, Xp_va, Xp_te, Xm_tr, Xm_va, Xm_te, ohe_b, ohe_p, ohe_m
        gc.collect()

    for name, o, t, fa in [
        ("stair_pair_c003", oof_a, test_a, fa_a),
        ("stair_pair_c006", oof_b, test_b, fa_b),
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
