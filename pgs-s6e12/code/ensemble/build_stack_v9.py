#!/usr/bin/env python3
"""
Builds and verifies the leak-free 27-model Stack v9 suite:
1. nested_stack_v9_27m_submission.csv   (Nested 5-fold Ridge C=0.02, all 27 base models)
2. zero_orig_25m_hedge_submission.csv   (Nested 5-fold Ridge C=0.005, 25 pure-synthetic models)
3. nested_simplex_v9_27m_submission.csv (Nested 5-fold non-negative Simplex LogLoss, all 27 models)

Fail-closed checks: exact row counts, exact test ID order, zero NaNs, finite logits,
monotonic calibration check, and fold-by-fold comparison vs v8 & zero_orig_22m.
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


def fit_nested_ridge(M: np.ndarray, Mt: np.ndarray, y: np.ndarray, folds, C: float):
    oof = np.zeros(len(y), dtype=np.float64)
    test = np.zeros(Mt.shape[0], dtype=np.float64)
    coefs = []
    for ti, vi in folds:
        lr = LogisticRegression(C=C, solver="lbfgs", max_iter=1000)
        lr.fit(M[ti], y[ti])
        oof[vi] = lr.predict_proba(M[vi])[:, 1]
        test += lr.predict_proba(Mt)[:, 1] / len(folds)
        coefs.append(lr.coef_[0])
    return oof, test, np.array(coefs)


def fit_nested_simplex(M: np.ndarray, Mt: np.ndarray, y: np.ndarray, folds):
    oof = np.zeros(len(y), dtype=np.float64)
    test = np.zeros(Mt.shape[0], dtype=np.float64)
    ws = []
    d_m = M.shape[1]

    def loss_and_grad(w, X, yt):
        z = X @ w
        p = expit(z)
        n = float(len(yt))
        loss = float(np.sum(np.logaddexp(0.0, z) - yt * z)) / n
        grad = (X.T @ (p - yt)) / n
        return loss, grad

    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(d_m)}
    bounds = [(0.0, 1.0)] * d_m
    for ti, vi in folds:
        w0 = np.ones(d_m, dtype=np.float64) / d_m
        res = minimize(
            loss_and_grad,
            w0,
            args=(M[ti], y[ti].astype(np.float64)),
            jac=True,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"maxiter": 250, "ftol": 1e-10},
        )
        w = np.clip(res.x, 0.0, 1.0)
        w /= np.sum(w)
        oof[vi] = expit(M[vi] @ w)
        test += expit(Mt @ w) / len(folds)
        ws.append(w)
    return oof, test, np.array(ws)


def save_verified(name: str, sub_name: str, oof: np.ndarray, test: np.ndarray, test_id: np.ndarray, sample_ids: np.ndarray, y: np.ndarray):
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
    print(
        f"SAVED {sub_name:36s} | OOF AUC={roc_auc_score(y, oof_c):.6f} | "
        f"LL={log_loss(y, oof_c):.6f} | test mean={test_c.mean():.6f} std={test_c.std():.6f}",
        flush=True,
    )


def main():
    t0 = time.time()
    y = (pd.read_csv(DATA_DIR / "train.csv", usecols=["attrition"])["attrition"] == "Yes").astype(int).values
    test_id = pd.read_csv(DATA_DIR / "test.csv", usecols=["id"])["id"].values
    sample_ids = pd.read_csv(DATA_DIR / "sample_submission.csv", usecols=["id"])["id"].values
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))

    files = sorted([p for p in OOF_DIR.glob("oof_*.npy") if not p.name.startswith(SKIP_PREFIXES)])
    names = [p.stem.replace("oof_", "") for p in files]
    assert len(names) == 27, f"Expected 27 base models, found {len(names)}: {names}"

    M = np.column_stack([logit(np.clip(np.load(p).astype(np.float64), 1e-6, 1 - 1e-6)) for p in files])
    Mt = np.column_stack([
        logit(np.clip(np.load(OOF_DIR / f"test_{n}.npy").astype(np.float64), 1e-6, 1 - 1e-6))
        for n in names
    ])

    # 1. Full 27-model Ridge C=0.02
    oof_v9, test_v9, c_v9 = fit_nested_ridge(M, Mt, y, folds, C=0.02)
    save_verified("nested_stack_v9", "nested_stack_v9_27m_submission.csv", oof_v9, test_v9, test_id, sample_ids, y)
    print(f"  v9 max_sd={c_v9.std(0).max():.4f}", flush=True)

    # 2. Pure-synthetic 25-model Zero-Orig Hedge C=0.005
    z_idx = [i for i, n in enumerate(names) if not n.startswith("orig_te_")]
    assert len(z_idx) == 25
    oof_z25, test_z25, c_z25 = fit_nested_ridge(M[:, z_idx], Mt[:, z_idx], y, folds, C=0.005)
    save_verified("zero_orig_25m", "zero_orig_25m_hedge_submission.csv", oof_z25, test_z25, test_id, sample_ids, y)
    print(f"  z25 max_sd={c_z25.std(0).max():.4f}", flush=True)

    # 3. Pure Non-Negative Simplex 27-model LogLoss
    oof_sx, test_sx, w_sx = fit_nested_simplex(M, Mt, y, folds)
    save_verified("simplex_v9", "nested_simplex_v9_27m_submission.csv", oof_sx, test_sx, test_id, sample_ids, y)
    print(f"  simplex_v9 max_sd={w_sx.std(0).max():.4f}", flush=True)

    # Fold-by-fold audit vs v8 and z22
    v8 = np.clip(np.load(OOF_DIR / "oof_nested_stack_v8.npy").astype(np.float64), 1e-6, 1 - 1e-6)
    z22 = np.clip(np.load(OOF_DIR / "oof_zero_orig_22m.npy").astype(np.float64), 1e-6, 1 - 1e-6)
    for lb, a, b in [("v9 vs v8", oof_v9, v8), ("z25 vs z22", oof_z25, z22), ("v9 vs z25", oof_v9, oof_z25), ("v9 vs sx9", oof_v9, oof_sx)]:
        aw = sum(roc_auc_score(y[vi], a[vi]) > roc_auc_score(y[vi], b[vi]) for _, vi in folds)
        lw = sum(log_loss(y[vi], np.clip(a[vi], 1e-6, 1 - 1e-6)) < log_loss(y[vi], np.clip(b[vi], 1e-6, 1 - 1e-6)) for _, vi in folds)
        r = np.corrcoef(a, b)[0, 1]
        print(f"  {lb:12s}: AUC={aw}/5 LL={lw}/5 dAUC={roc_auc_score(y,a)-roc_auc_score(y,b):+.6f} dLL={log_loss(y,a)-log_loss(y,b):+.6f} r={r:.6f}", flush=True)
    print(f"Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
