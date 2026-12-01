#!/usr/bin/env python3
"""
Stage 3: Strictly Nested 5-Fold Meta-Stacker for S6E12.

Evaluates available OOF/test predictions in oof_preds/ using:
1. Simple equal logit average of top diverse models
2. Nested 5-fold Ridge Logistic Regression (C=0.05, C=0.5) in logit space
3. Nested 5-fold Non-Negative Least Squares / Simplex weights in logit space

Generates a verified submission file in submission/.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit, expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
from sklearn.model_selection import StratifiedKFold

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
from features import resolve_competition_paths

DATA_DIR, OOF_DIR, SUB_DIR, IS_KAGGLE = resolve_competition_paths()
SUB_DIR.mkdir(parents=True, exist_ok=True)


def main():
    train_df = pd.read_csv(DATA_DIR / "train.csv", usecols=["attrition"])
    test_df = pd.read_csv(DATA_DIR / "test.csv", usecols=["id"])
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    y = (train_df["attrition"] == "Yes").astype(np.int32).values

    candidates = [
        "res_lgb4",
        "res_xgb3",
        "res_xgb2",
        "std_lgb7",
        "baseline_lgb",
        "spline_gam",
        "baseline_lr",
    ]

    models = []
    oofs = []
    tests = []
    print("=" * 80)
    print("STAGE 3: STRICTLY NESTED 5-FOLD META-ENSEMBLE EVALUATION")
    print("=" * 80)
    for name in candidates:
        oof_p = OOF_DIR / f"oof_{name}.npy"
        test_p = OOF_DIR / f"test_{name}.npy"
        if oof_p.exists() and test_p.exists():
            o = np.load(oof_p)
            t = np.load(test_p)
            auc = roc_auc_score(y, o)
            pr = average_precision_score(y, o)
            ll = log_loss(y, o)
            print(f"  {name:16s} | OOF AUC={auc:.6f} | PR-AUC={pr:.6f} | LogLoss={ll:.6f}")
            models.append(name)
            oofs.append(o)
            tests.append(t)

    X_oof = np.column_stack([logit(np.clip(o, 1e-6, 1 - 1e-6)) for o in oofs])
    X_test = np.column_stack([logit(np.clip(t, 1e-6, 1 - 1e-6)) for t in tests])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 1. Equal Logit Average of top 4 GBDTs (res_lgb4, res_xgb3, res_xgb2, std_lgb7)
    top_idx = [i for i, m in enumerate(models) if m in {"res_lgb4", "res_xgb3", "res_xgb2", "std_lgb7"}]
    if top_idx:
        eq_oof = expit(X_oof[:, top_idx].mean(axis=1))
        print(f"\n[Equal Logit Blend ({'+'.join(models[i] for i in top_idx)})] OOF AUC={roc_auc_score(y, eq_oof):.6f} | LogLoss={log_loss(y, eq_oof):.6f}")

    # 2. Strictly Nested Ridge LR Stacker in Logit Space
    best_name, best_auc, best_oof, best_test = None, -1.0, None, None
    for c_val in [0.01, 0.05, 0.2, 1.0]:
        nested_oof = np.zeros(len(y), dtype=np.float64)
        nested_test = np.zeros(len(test_df), dtype=np.float64)
        coefs = []
        for tr_idx, va_idx in skf.split(X_oof, y):
            meta = LogisticRegression(C=c_val, max_iter=500, solver="lbfgs")
            meta.fit(X_oof[tr_idx], y[tr_idx])
            nested_oof[va_idx] = meta.predict_proba(X_oof[va_idx])[:, 1]
            nested_test += meta.predict_proba(X_test)[:, 1] / skf.n_splits
            coefs.append(meta.coef_[0])

        auc = roc_auc_score(y, nested_oof)
        ll = log_loss(y, nested_oof)
        mean_coef = np.mean(coefs, axis=0)
        print(f"[Nested Ridge LR C={c_val:<4}] OOF AUC={auc:.6f} | LogLoss={ll:.6f} | Coefs={dict(zip(models, np.round(mean_coef, 4)))}")
        if auc > best_auc:
            best_auc = auc
            best_name = f"ridge_C{c_val}"
            best_oof = nested_oof
            best_test = nested_test

    # 3. Nested Simplex Logit Blend (non-negative sum-to-1 weights, fit strictly in-fold)
    simplex_oof = np.zeros(len(y), dtype=np.float64)
    simplex_test = np.zeros(len(test_df), dtype=np.float64)
    s_weights = []
    for tr_idx, va_idx in skf.split(X_oof, y):
        n_m = X_oof.shape[1]
        def loss_fn(w):
            w = np.maximum(w, 0.0)
            w /= (w.sum() + 1e-12)
            p = expit(X_oof[tr_idx] @ w)
            return log_loss(y[tr_idx], p)

        res = minimize(loss_fn, np.ones(n_m) / n_m, method="Nelder-Mead", options={"maxiter": 400})
        w = np.maximum(res.x, 0.0)
        w /= w.sum()
        s_weights.append(w)
        simplex_oof[va_idx] = expit(X_oof[va_idx] @ w)
        simplex_test += expit(X_test @ w) / skf.n_splits

    s_auc = roc_auc_score(y, simplex_oof)
    s_ll = log_loss(y, simplex_oof)
    mean_sw = np.mean(s_weights, axis=0)
    print(f"[Nested Simplex LogLoss  ] OOF AUC={s_auc:.6f} | LogLoss={s_ll:.6f} | Weights={dict(zip(models, np.round(mean_sw, 4)))}")

    if s_auc > best_auc:
        best_auc = s_auc
        best_name = "simplex_logloss"
        best_oof = simplex_oof
        best_test = simplex_test

    np.save(OOF_DIR / "oof_nested_stack_v1.npy", best_oof)
    np.save(OOF_DIR / "test_nested_stack_v1.npy", best_test)

    sub = pd.DataFrame({"id": test_df["id"].values, "attrition": np.clip(best_test, 1e-6, 1.0 - 1e-6)})
    assert len(sub) == len(sample_sub)
    assert (sub["id"].values == sample_sub["id"].values).all()
    assert not sub["attrition"].isna().any()

    out_path = SUB_DIR / "nested_spline_residual_stack_v1_submission.csv"
    sub.to_csv(out_path, index=False)
    print(f"\nSelected best nested stack ({best_name}): OOF AUC={best_auc:.6f}")
    print(f"Saved verified submission: {out_path} ({len(sub):,} rows, mean pred={sub['attrition'].mean():.6f})")


if __name__ == "__main__":
    main()
