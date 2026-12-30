#!/usr/bin/env python3
"""
Builds and verifies the leak-free 35-model Stack v12 suite:
1. nested_stack_v12_35m_submission.csv   (Nested 5-fold Ridge, all 35 base models)
2. zero_orig_33m_hedge_submission.csv    (Nested 5-fold Ridge, 33 pure-synthetic models)
3. nested_simplex_v12_35m_submission.csv (Nested 5-fold non-negative Simplex LogLoss, all 35 models)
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
    print(f"Building Stack v12 from {len(names)} base models...", flush=True)
    M = np.column_stack([logit(np.clip(np.load(p).astype(np.float64), 1e-6, 1 - 1e-6)) for p in files])
    Mt = np.column_stack([logit(np.clip(np.load(OOF_DIR / f"test_{n}.npy").astype(np.float64), 1e-6, 1 - 1e-6)) for n in names])

    best_v12 = None
    for C in (0.005, 0.01, 0.02):
        o, t, cs = fit_nested_ridge(M, Mt, y, folds, C=C)
        a, ll = roc_auc_score(y, o), log_loss(y, o)
        print(f"  v12 ({len(names)}m, C={C:<5}): AUC={a:.6f} LL={ll:.6f} max_sd={cs.std(0).max():.4f}", flush=True)
        if best_v12 is None or a > best_v12[0]:
            best_v12 = (a, ll, C, o, t, cs)
    _, _, C_v12, oof_v12, test_v12, c_v12 = best_v12
    save_verified("nested_stack_v12", "nested_stack_v12_35m_submission.csv", oof_v12, test_v12, test_id, sample_ids, y)

    z_idx = [i for i, n in enumerate(names) if not n.startswith("orig_te_")]
    best_z = None
    for C in (0.005, 0.01, 0.02):
        o, t, cs = fit_nested_ridge(M[:, z_idx], Mt[:, z_idx], y, folds, C=C)
        a, ll = roc_auc_score(y, o), log_loss(y, o)
        print(f"  zero_orig ({len(z_idx)}m, C={C:<5}): AUC={a:.6f} LL={ll:.6f} max_sd={cs.std(0).max():.4f}", flush=True)
        if best_z is None or a > best_z[0]:
            best_z = (a, ll, C, o, t, cs)
    _, _, C_z, oof_z33, test_z33, c_z33 = best_z
    save_verified("zero_orig_33m", "zero_orig_33m_hedge_submission.csv", oof_z33, test_z33, test_id, sample_ids, y)

    oof_sx, test_sx, w_sx = fit_nested_simplex(M, Mt, y, folds)
    save_verified("simplex_v12", "nested_simplex_v12_35m_submission.csv", oof_sx, test_sx, test_id, sample_ids, y)
    print(f"  simplex_v12 max_sd={w_sx.std(0).max():.4f}", flush=True)

    v11 = np.clip(np.load(OOF_DIR / "oof_nested_stack_v11.npy").astype(np.float64), 1e-6, 1 - 1e-6)
    z30 = np.clip(np.load(OOF_DIR / "oof_zero_orig_30m.npy").astype(np.float64), 1e-6, 1 - 1e-6)
    for lb, a, b in [("v12 vs v11", oof_v12, v11), ("z33 vs z30", oof_z33, z30), ("v12 vs z33", oof_v12, oof_z33), ("v12 vs sx12", oof_v12, oof_sx)]:
        aw = sum(roc_auc_score(y[vi], a[vi]) > roc_auc_score(y[vi], b[vi]) for _, vi in folds)
        lw = sum(log_loss(y[vi], np.clip(a[vi], 1e-6, 1 - 1e-6)) < log_loss(y[vi], np.clip(b[vi], 1e-6, 1 - 1e-6)) for _, vi in folds)
        r = np.corrcoef(a, b)[0, 1]
        print(f"  {lb:12s}: AUC={aw}/5 LL={lw}/5 dAUC={roc_auc_score(y,a)-roc_auc_score(y,b):+.6f} dLL={log_loss(y,a)-log_loss(y,b):+.6f} r={r:.6f}", flush=True)

    print(f"\nTop Ridge weights in v12 (C={C_v12}):")
    for i in np.argsort(-np.abs(c_v12.mean(0)))[:18]:
        print(f"  {names[i]:20s} {c_v12[:,i].mean():+.4f} +- {c_v12[:,i].std():.4f}")

    print("\nSimplex v12 weights (>= 0.01):")
    for i in np.argsort(-w_sx.mean(0)):
        if w_sx[:, i].mean() >= 0.01:
            print(f"  {names[i]:20s} {w_sx[:,i].mean():.4f} +- {w_sx[:,i].std():.4f}")

    print(f"Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
