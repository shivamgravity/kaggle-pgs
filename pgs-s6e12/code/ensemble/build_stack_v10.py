#!/usr/bin/env python3
"""
Builds and verifies the leak-free 29-model Stack v10 suite:
1. nested_stack_v10_29m_submission.csv   (Nested 5-fold Ridge C=0.01, all 29 base models)
2. zero_orig_27m_hedge_submission.csv    (Nested 5-fold Ridge C=0.01, 27 pure-synthetic models)
3. nested_simplex_v10_29m_submission.csv (Nested 5-fold non-negative Simplex LogLoss, all 29 models)
"""

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
from features import resolve_competition_paths

DATA_DIR, OOF_DIR, SUB_DIR, _ = resolve_competition_paths()
SKIP_PREFIXES = ("oof_nested_stack", "oof_simplex", "oof_zero_orig", "oof_v2_newton")


def fit_nested_ridge(M, Mt, y, folds, C):
    oof = np.zeros(len(y), dtype=np.float64)
    test = np.zeros(Mt.shape[0], dtype=np.float64)
    coefs = []
    for ti, vi in folds:
        lr = LogisticRegression(C=C, solver="lbfgs", max_iter=1000).fit(M[ti], y[ti])
        oof[vi] = lr.predict_proba(M[vi])[:, 1]
        test += lr.predict_proba(Mt)[:, 1] / len(folds)
        coefs.append(lr.coef_[0])
    return oof, test, np.array(coefs)


def fit_nested_simplex(M, Mt, y, folds):
    oof = np.zeros(len(y), dtype=np.float64)
    test = np.zeros(Mt.shape[0], dtype=np.float64)
    ws = []
    d_m = M.shape[1]

    def lg(w, X, yt):
        z = X @ w
        p = expit(z)
        n = float(len(yt))
        return float(np.sum(np.logaddexp(0.0, z) - yt * z)) / n, (X.T @ (p - yt)) / n

    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(d_m)}
    bounds = [(0.0, 1.0)] * d_m
    for ti, vi in folds:
        res = minimize(lg, np.ones(d_m) / d_m, args=(M[ti], y[ti].astype(np.float64)), jac=True,
                       method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 250, "ftol": 1e-10})
        w = np.clip(res.x, 0.0, 1.0)
        w /= w.sum()
        oof[vi] = expit(M[vi] @ w)
        test += expit(Mt @ w) / len(folds)
        ws.append(w)
    return oof, test, np.array(ws)


def save_verified(name, sub_name, oof, test, test_id, sample_ids, y):
    oof_c = np.clip(oof, 1e-6, 1.0 - 1e-6)
    test_c = np.clip(test, 1e-6, 1.0 - 1e-6)
    assert len(oof_c) == len(y) and len(test_c) == len(test_id)
    assert np.isfinite(oof_c).all() and np.isfinite(test_c).all()
    assert (test_id == sample_ids).all()
    np.save(OOF_DIR / f"oof_{name}.npy", oof_c.astype(np.float32))
    np.save(OOF_DIR / f"test_{name}.npy", test_c.astype(np.float32))
    sub = pd.DataFrame({"id": test_id, "attrition": test_c})
    assert sub.isna().sum().sum() == 0 and len(sub) == 299867
    tmp = SUB_DIR / f".{sub_name}.tmp"
    out = SUB_DIR / sub_name
    sub.to_csv(tmp, index=False)
    tmp.replace(out)
    print(f"SAVED {sub_name:38s} | AUC={roc_auc_score(y, oof_c):.6f} | LL={log_loss(y, oof_c):.6f} | test={test_c.mean():.6f}+-{test_c.std():.6f}", flush=True)


def main():
    t0 = time.time()
    y = (pd.read_csv(DATA_DIR / "train.csv", usecols=["attrition"])["attrition"] == "Yes").astype(int).values
    test_id = pd.read_csv(DATA_DIR / "test.csv", usecols=["id"])["id"].values
    sample_ids = pd.read_csv(DATA_DIR / "sample_submission.csv", usecols=["id"])["id"].values
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))

    files = sorted([p for p in OOF_DIR.glob("oof_*.npy") if not p.name.startswith(SKIP_PREFIXES)])
    names = [p.stem.replace("oof_", "") for p in files]
    print(f"Building Stack v10 from {len(names)} base models...", flush=True)
    M = np.column_stack([logit(np.clip(np.load(p).astype(np.float64), 1e-6, 1 - 1e-6)) for p in files])
    Mt = np.column_stack([logit(np.clip(np.load(OOF_DIR / f"test_{n}.npy").astype(np.float64), 1e-6, 1 - 1e-6)) for n in names])

    oof_v10, test_v10, c_v10 = fit_nested_ridge(M, Mt, y, folds, C=0.01)
    save_verified("nested_stack_v10", "nested_stack_v10_29m_submission.csv", oof_v10, test_v10, test_id, sample_ids, y)
    print(f"  v10 max_sd={c_v10.std(0).max():.4f}", flush=True)

    z_idx = [i for i, n in enumerate(names) if not n.startswith("orig_te_")]
    oof_z27, test_z27, c_z27 = fit_nested_ridge(M[:, z_idx], Mt[:, z_idx], y, folds, C=0.01)
    save_verified("zero_orig_27m", "zero_orig_27m_hedge_submission.csv", oof_z27, test_z27, test_id, sample_ids, y)
    print(f"  z27 max_sd={c_z27.std(0).max():.4f}", flush=True)

    oof_sx, test_sx, w_sx = fit_nested_simplex(M, Mt, y, folds)
    save_verified("simplex_v10", "nested_simplex_v10_29m_submission.csv", oof_sx, test_sx, test_id, sample_ids, y)
    print(f"  simplex_v10 max_sd={w_sx.std(0).max():.4f}", flush=True)

    v9 = np.clip(np.load(OOF_DIR / "oof_nested_stack_v9.npy").astype(np.float64), 1e-6, 1 - 1e-6)
    z25 = np.clip(np.load(OOF_DIR / "oof_zero_orig_25m.npy").astype(np.float64), 1e-6, 1 - 1e-6)
    for lb, a, b in [("v10 vs v9", oof_v10, v9), ("z27 vs z25", oof_z27, z25), ("z27 vs v9", oof_z27, v9)]:
        aw = sum(roc_auc_score(y[vi], a[vi]) > roc_auc_score(y[vi], b[vi]) for _, vi in folds)
        lw = sum(log_loss(y[vi], np.clip(a[vi], 1e-6, 1 - 1e-6)) < log_loss(y[vi], np.clip(b[vi], 1e-6, 1 - 1e-6)) for _, vi in folds)
        print(f"  {lb:12s}: AUC={aw}/5 LL={lw}/5 dAUC={roc_auc_score(y,a)-roc_auc_score(y,b):+.6f} dLL={log_loss(y,a)-log_loss(y,b):+.6f}", flush=True)
    print(f"Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
