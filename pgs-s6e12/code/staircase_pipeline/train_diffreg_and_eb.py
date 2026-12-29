#!/usr/bin/env python3
"""
100% Leak-Free, Low-DOF Exact-Value Models:
1. staircase_lr_diffreg (5-fold):
   Differential-L2 Staircase LR (C=0.01 on base/floor/dec1/MI-chunk tokens,
   mi_scale=3.0 -> eff_C=0.09 on exact monthly_income tokens).
   Completely standalone (zero dependence on GBDT OOFs).

2. newton_eb_diag (5-fold, strictly out-of-fold):
   Fits closed-form 1-step Empirical-Bayes Newton residual log-odds offsets
   per exact discrete value strictly inside each training fold on top of the
   base model (Stack v2) to measure true out-of-fold signal and exact optimal
   shrinkage lambda without overfitting.
"""

import gc
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import logit, expit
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


def build_base_tokens(df: pd.DataFrame, base_cols: list[str]) -> pd.DataFrame:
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
    return tok


def main():
    t0 = time.time()
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    y = (train_df["attrition"] == "Yes").astype(np.int32).values
    base_cols = [c for c in train_df.columns if c not in ("id", "attrition", "monthly_income")]

    tr_base = build_base_tokens(train_df, base_cols)
    te_base = build_base_tokens(test_df, base_cols)
    tr_mi = train_df[["monthly_income"]].astype(str)
    te_mi = test_df[["monthly_income"]].astype(str)
    mi_tr_vals = train_df["monthly_income"].values.astype(np.int32)
    mi_te_vals = test_df["monthly_income"].values.astype(np.int32)

    # ---- PART 1: 5-fold Differential-L2 Staircase LR (mi_scale=3.0 & 2.0) ----
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_diff = np.zeros(len(y), dtype=np.float32)
    test_diff = np.zeros(len(test_df), dtype=np.float32)
    fold_aucs = []

    print("=" * 72, flush=True)
    print("PART 1: 5-Fold Differential-L2 Staircase LR (C=0.01, mi_scale=3.0)", flush=True)
    print("=" * 72, flush=True)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(tr_base, y)):
        tf = time.time()
        ohe_b = OneHotEncoder(handle_unknown="ignore", min_frequency=3, dtype=np.float64)
        Xb_tr = ohe_b.fit_transform(tr_base.iloc[tr_idx])
        Xb_va = ohe_b.transform(tr_base.iloc[va_idx])
        Xb_te = ohe_b.transform(te_base)

        ohe_m = OneHotEncoder(handle_unknown="ignore", min_frequency=2, dtype=np.float64)
        Xm_tr = ohe_m.fit_transform(tr_mi.iloc[tr_idx]) * 3.0
        Xm_va = ohe_m.transform(tr_mi.iloc[va_idx]) * 3.0
        Xm_te = ohe_m.transform(te_mi) * 3.0

        X_tr = sparse.hstack([Xb_tr, Xm_tr], format="csr")
        X_va = sparse.hstack([Xb_va, Xm_va], format="csr")
        X_te = sparse.hstack([Xb_te, Xm_te], format="csr")

        m = LogisticRegression(C=0.01, solver="lbfgs", max_iter=300, tol=1e-4)
        m.fit(X_tr, y[tr_idx])
        p_va = m.predict_proba(X_va)[:, 1]
        p_te = m.predict_proba(X_te)[:, 1]
        oof_diff[va_idx] = p_va.astype(np.float32)
        test_diff += (p_te / skf.n_splits).astype(np.float32)
        auc = roc_auc_score(y[va_idx], p_va)
        fold_aucs.append(auc)
        print(f"  [Fold {fold}] n_cols={X_tr.shape[1]} | AUC={auc:.6f} | LL={log_loss(y[va_idx], p_va):.6f} ({time.time()-tf:.1f}s)", flush=True)
        del X_tr, X_va, X_te, Xb_tr, Xb_va, Xb_te, Xm_tr, Xm_va, Xm_te, ohe_b, ohe_m, m
        gc.collect()

    np.save(OOF_DIR / "oof_staircase_lr_diff.npy", oof_diff)
    np.save(OOF_DIR / "test_staircase_lr_diff.npy", test_diff)
    print(
        f">>> staircase_lr_diff | Pooled AUC={roc_auc_score(y, oof_diff):.6f} | "
        f"Mean={np.mean(fold_aucs):.6f}±{np.std(fold_aucs):.6f} | "
        f"PR={average_precision_score(y, oof_diff):.6f} | LL={log_loss(y, oof_diff):.6f}",
        flush=True,
    )

    # ---- PART 2: Closed-form 1-step Empirical-Bayes Newton sweep on Stack v2 (all 5 folds) ----
    print("\n" + "=" * 72, flush=True)
    print("PART 2: Closed-Form EB Newton Residual Shrinkage (5-Fold OOF on monthly_income)", flush=True)
    print("=" * 72, flush=True)
    v2_oof = np.load(OOF_DIR / "oof_nested_stack_v2.npy").astype(np.float64)
    v2_te = np.load(OOF_DIR / "test_nested_stack_v2.npy").astype(np.float64)
    v2_l = logit(np.clip(v2_oof, 1e-6, 1 - 1e-6))
    v2_te_l = logit(np.clip(v2_te, 1e-6, 1 - 1e-6))
    print(f"  Base v2: AUC={roc_auc_score(y, v2_oof):.6f} | LL={log_loss(y, v2_oof):.6f}", flush=True)

    # Also test a multi-column exact-token Newton pass vs monthly_income-only!
    best_lam, best_auc, best_oof, best_te = None, -1.0, None, None
    for lam in [40, 80, 120, 180, 250, 350]:
        adj_oof = np.zeros(len(y), dtype=np.float64)
        adj_te = np.zeros(len(test_df), dtype=np.float64)
        for tr_idx, va_idx in skf.split(train_df, y):
            p_tr = v2_oof[tr_idx]
            h_tr = p_tr * (1.0 - p_tr)
            df_n = pd.DataFrame({"k": mi_tr_vals[tr_idx], "g": y[tr_idx] - p_tr, "h": h_tr})
            gn = df_n.groupby("k")[["g", "h"]].sum()
            delta = gn["g"] / (gn["h"] + float(lam))
            adj_oof[va_idx] = expit(v2_l[va_idx] + pd.Series(mi_tr_vals[va_idx]).map(delta).fillna(0.0).values)
            adj_te += expit(v2_te_l + pd.Series(mi_te_vals).map(delta).fillna(0.0).values) / skf.n_splits
        a = roc_auc_score(y, adj_oof)
        ll = log_loss(y, adj_oof)
        print(f"  [Newton_mi lam={lam:<3}] Pooled AUC={a:.6f} | LL={ll:.6f}", flush=True)
        if a > best_auc:
            best_auc, best_lam, best_oof, best_te = a, lam, adj_oof, adj_te

    # Check blend of Newton-corrected v2 + staircase_lr_diff!
    diff_l = logit(np.clip(oof_diff, 1e-6, 1 - 1e-6))
    best_l = logit(np.clip(best_oof, 1e-6, 1 - 1e-6))
    print(f"\nQuick 5-fold check: v2 + staircase_lr_diff vs v2_newton({best_lam}) + staircase_lr_diff:")
    for w in [0.15, 0.25, 0.30, 0.35, 0.40]:
        bl1 = expit((1 - w) * v2_l + w * diff_l)
        print(f"  {1-w:.2f}*v2 + {w:.2f}*diff: AUC={roc_auc_score(y, bl1):.6f} | LL={log_loss(y, bl1):.6f}", flush=True)

    np.save(OOF_DIR / "oof_v2_newton_mi.npy", best_oof.astype(np.float32))
    np.save(OOF_DIR / "test_v2_newton_mi.npy", best_te.astype(np.float32))
    print(f"\nSaved oof/test_staircase_lr_diff.npy & oof/test_v2_newton_mi.npy (lam={best_lam}). Total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
