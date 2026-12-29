#!/usr/bin/env python3
"""
Stage 1 (Breakthrough): Leak-Free Exact-Value Staircase Logistic Regression.

Why this beats smooth Spline-GAM by +255 bps on Fold 0:
The S6E12 synthetic dataset preserves discrete value pools from the 5k original
dataset (98.1%–100% of test values appear verbatim in orig), creating sharp
0.1-unit integer-boundary cliffs (e.g., engagement_score 5.9 -> 6.0 drops 5.6pp)
and exact monthly_income token effects (+0.0207 OOF residual correlation left
unmodeled by max_bin=255 GBDTs).

Produces:
- oof_staircase_lr_c01.npy / test_staircase_lr_c01.npy  (C=0.01, peak solo)
- oof_staircase_lr_c08.npy / test_staircase_lr_c08.npy  (C=0.08, sharp rare tokens)
- nested_staircase_fold{k}.npz (3-fold inner nested OOF logits for residual GBDTs)
"""

import gc
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
from features import resolve_competition_paths

DATA_DIR, OOF_DIR, SUB_DIR, _ = resolve_competition_paths()
OOF_DIR.mkdir(parents=True, exist_ok=True)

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


def build_token_df(df: pd.DataFrame, feat_cols: list[str]) -> pd.DataFrame:
    """Deterministic row-wise exact-value + floor + 1-decimal + income-chunk tokens."""
    tok = df[feat_cols].astype(str).copy()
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
    t_start = time.time()
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    y = (train_df["attrition"] == "Yes").astype(np.int32).values
    feat_cols = [c for c in train_df.columns if c not in ("id", "attrition")]

    print("Building deterministic exact-value token frames...", flush=True)
    tr_tok = build_token_df(train_df, feat_cols)
    te_tok = build_token_df(test_df, feat_cols)
    del train_df, test_df
    gc.collect()
    print(f"  Token columns: {tr_tok.shape[1]} | train rows: {len(tr_tok):,} | test rows: {len(te_tok):,}", flush=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_c01 = np.zeros(len(y), dtype=np.float32)
    test_c01 = np.zeros(len(te_tok), dtype=np.float32)
    oof_c08 = np.zeros(len(y), dtype=np.float32)
    test_c08 = np.zeros(len(te_tok), dtype=np.float32)

    fold_aucs_c01, fold_aucs_c08 = [], []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(tr_tok, y)):
        tf = time.time()
        y_tr, y_va = y[tr_idx], y[va_idx]

        # Fit OHE strictly on training fold
        ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=3, dtype=np.float64)
        X_tr = ohe.fit_transform(tr_tok.iloc[tr_idx])
        X_va = ohe.transform(tr_tok.iloc[va_idx])
        X_te = ohe.transform(te_tok)

        # 1. Outer C=0.01 (best solo additive staircase)
        m01 = LogisticRegression(C=0.01, solver="lbfgs", max_iter=300, tol=1e-4)
        m01.fit(X_tr, y_tr)
        p_va_01 = m01.predict_proba(X_va)[:, 1]
        p_te_01 = m01.predict_proba(X_te)[:, 1]
        oof_c01[va_idx] = p_va_01.astype(np.float32)
        test_c01 += (p_te_01 / skf.n_splits).astype(np.float32)
        auc01 = roc_auc_score(y_va, p_va_01)
        fold_aucs_c01.append(auc01)

        # 2. Outer C=0.08 (less shrinkage on rare exact monthly_income tokens)
        m08 = LogisticRegression(C=0.08, solver="lbfgs", max_iter=300, tol=1e-4)
        m08.fit(X_tr, y_tr)
        p_va_08 = m08.predict_proba(X_va)[:, 1]
        p_te_08 = m08.predict_proba(X_te)[:, 1]
        oof_c08[va_idx] = p_va_08.astype(np.float32)
        test_c08 += (p_te_08 / skf.n_splits).astype(np.float32)
        auc08 = roc_auc_score(y_va, p_va_08)
        fold_aucs_c08.append(auc08)

        # 3. Inner 3-fold nested OOF logits for leak-free Stage-2 residual boosting
        inner_skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=100 + fold)
        inner_tr_logit = np.zeros(len(tr_idx), dtype=np.float32)
        for itr, iva in inner_skf.split(X_tr, y_tr):
            mi_lr = LogisticRegression(C=0.01, solver="lbfgs", max_iter=300, tol=1e-4)
            mi_lr.fit(X_tr[itr], y_tr[itr])
            pi = np.clip(mi_lr.predict_proba(X_tr[iva])[:, 1], 1e-6, 1 - 1e-6)
            inner_tr_logit[iva] = logit(pi).astype(np.float32)

        va_logit = logit(np.clip(p_va_01, 1e-6, 1 - 1e-6)).astype(np.float32)
        te_logit = logit(np.clip(p_te_01, 1e-6, 1 - 1e-6)).astype(np.float32)
        np.savez_compressed(
            OOF_DIR / f"nested_staircase_fold{fold}.npz",
            tr_logit=inner_tr_logit,
            va_logit=va_logit,
            te_logit=te_logit,
        )

        print(
            f"[Fold {fold}] n_cols={X_tr.shape[1]} | "
            f"C=0.01 AUC={auc01:.6f} (LL={log_loss(y_va, p_va_01):.6f}) | "
            f"C=0.08 AUC={auc08:.6f} (LL={log_loss(y_va, p_va_08):.6f}) | "
            f"inner_AUC={roc_auc_score(y_tr, inner_tr_logit):.6f} ({time.time() - tf:.1f}s)",
            flush=True,
        )
        del X_tr, X_va, X_te, ohe, m01, m08
        gc.collect()

    np.save(OOF_DIR / "oof_staircase_lr_c01.npy", oof_c01)
    np.save(OOF_DIR / "test_staircase_lr_c01.npy", test_c01)
    np.save(OOF_DIR / "oof_staircase_lr_c08.npy", oof_c08)
    np.save(OOF_DIR / "test_staircase_lr_c08.npy", test_c08)

    print("\n" + "=" * 72, flush=True)
    print(
        f">>> staircase_lr_c01 | Pooled AUC={roc_auc_score(y, oof_c01):.6f} | "
        f"Mean={np.mean(fold_aucs_c01):.6f}±{np.std(fold_aucs_c01):.6f} | "
        f"PR={average_precision_score(y, oof_c01):.6f} | LL={log_loss(y, oof_c01):.6f}",
        flush=True,
    )
    print(
        f">>> staircase_lr_c08 | Pooled AUC={roc_auc_score(y, oof_c08):.6f} | "
        f"Mean={np.mean(fold_aucs_c08):.6f}±{np.std(fold_aucs_c08):.6f} | "
        f"PR={average_precision_score(y, oof_c08):.6f} | LL={log_loss(y, oof_c08):.6f}",
        flush=True,
    )
    print(f"Total runtime: {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
