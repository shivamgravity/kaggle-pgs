#!/usr/bin/env python3
"""
Builds and verifies the clean, pruned, low-DOF Dec 31 final submission suite.

Drops 4 noisy/miscalibrated legacy models caught by the forensic audit:
- realmlp_gpu       (Dec 1 label-smoothing miscalibration: LL=0.3641, mean=0.208)
- baseline_lr       (dominated raw-feature LR: AUC=0.831049)
- staircase_lr_diff (redundant zero-weight duplicate in v9/v10/v11)
- allpair_mf_4k     (strictly dominated duplicate of allpair_mf_600 in stack)

Also excludes the 3 saturated v12 deeper trees (te_res_lgb4/cb5/xgb3) to keep DOF tight.
Outputs atomically after fail-closed checks:
1. final_pruned_28m_submission.csv         (Nested 5-fold Ridge C=0.01, 28 clean models)
2. final_zero_orig_26m_submission.csv      (Nested 5-fold Ridge C=0.01, 26 pure-synthetic models)
3. final_pruned_simplex_28m_submission.csv (Nested 5-fold non-negative Simplex LogLoss, 28 models)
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
SKIP_PREFIXES = ("oof_nested_stack", "oof_simplex", "oof_zero_orig", "oof_v2_newton", "oof_final_")
DROP_LEGACY = {"realmlp_gpu", "baseline_lr", "staircase_lr_diff", "allpair_mf_4k"}
V12_SATURATED = {"te_res_lgb4", "te_res_cb5", "te_res_xgb3"}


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
        res = minimize(
            lg, np.ones(d_m) / d_m, args=(M[ti], y[ti].astype(np.float64)), jac=True,
            method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 250, "ftol": 1e-10},
        )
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
    print(
        f"SAVED {sub_name:40s} | AUC={roc_auc_score(y, oof_c):.6f} | LL={log_loss(y, oof_c):.6f} | "
        f"OOF={oof_c.mean():.5f}+-{oof_c.std():.5f} | TEST={test_c.mean():.5f}+-{test_c.std():.5f}",
        flush=True,
    )


def main():
    t0 = time.time()
    y = (pd.read_csv(DATA_DIR / "train.csv", usecols=["attrition"])["attrition"] == "Yes").astype(int).values
    test_id = pd.read_csv(DATA_DIR / "test.csv", usecols=["id"])["id"].values
    sample_ids = pd.read_csv(DATA_DIR / "sample_submission.csv", usecols=["id"])["id"].values
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))

    files = sorted([p for p in OOF_DIR.glob("oof_*.npy") if not p.name.startswith(SKIP_PREFIXES)])
    all_names = [p.stem.replace("oof_", "") for p in files]
    M_all = np.column_stack([logit(np.clip(np.load(p).astype(np.float64), 1e-6, 1 - 1e-6)) for p in files])
    Mt_all = np.column_stack([logit(np.clip(np.load(OOF_DIR / f"test_{n}.npy").astype(np.float64), 1e-6, 1 - 1e-6)) for n in all_names])

    keep_28 = [i for i, n in enumerate(all_names) if n not in DROP_LEGACY and n not in V12_SATURATED]
    names_28 = [all_names[i] for i in keep_28]
    assert len(names_28) == 28, f"Expected 28, got {len(names_28)}: {names_28}"
    M28, Mt28 = M_all[:, keep_28], Mt_all[:, keep_28]

    # 1. Pruned 28m Ridge (check C=0.005/0.01/0.02 plateau)
    print("=== Pruned 28m Ridge Plateau Check ===", flush=True)
    for C in (0.005, 0.01, 0.02):
        o, t, cs = fit_nested_ridge(M28, Mt28, y, folds, C=C)
        mw = cs.mean(0)
        print(f"  28m C={C:<5}: AUC={roc_auc_score(y,o):.6f} LL={log_loss(y,o):.6f} sum|w|={np.abs(mw).sum():.2f} sum(w)={mw.sum():.3f} max_sd={cs.std(0).max():.4f}", flush=True)
        if C == 0.01:
            oof_p28, test_p28, c_p28 = o, t, cs
    save_verified("final_pruned_28m", "final_pruned_28m_submission.csv", oof_p28, test_p28, test_id, sample_ids, y)

    # Quick audit: does adding the 3 v12 deeper trees improve pruned 28m?
    keep_31 = [i for i, n in enumerate(all_names) if n not in DROP_LEGACY]
    o31, _, cs31 = fit_nested_ridge(M_all[:, keep_31], Mt_all[:, keep_31], y, folds, C=0.01)
    print(f"  Audit check 31m (+v12 trio, C=0.01): AUC={roc_auc_score(y,o31):.6f} LL={log_loss(y,o31):.6f} max_sd={cs31.std(0).max():.4f}", flush=True)

    # 2. Pruned Pure-Synthetic Zero-Orig 26m Ridge (check C=0.005/0.01/0.02 plateau)
    keep_z26 = [i for i, n in enumerate(names_28) if not n.startswith("orig_te_")]
    assert len(keep_z26) == 26
    print("=== Pruned Zero-Orig 26m Ridge Plateau Check ===", flush=True)
    for C in (0.005, 0.01, 0.02):
        o, t, cs = fit_nested_ridge(M28[:, keep_z26], Mt28[:, keep_z26], y, folds, C=C)
        mw = cs.mean(0)
        print(f"  z26 C={C:<5}: AUC={roc_auc_score(y,o):.6f} LL={log_loss(y,o):.6f} sum|w|={np.abs(mw).sum():.2f} sum(w)={mw.sum():.3f} max_sd={cs.std(0).max():.4f}", flush=True)
        if C == 0.01:
            oof_z26, test_z26, c_z26 = o, t, cs
    save_verified("final_zero_orig_26m", "final_zero_orig_26m_submission.csv", oof_z26, test_z26, test_id, sample_ids, y)

    # 3. Pure Non-Negative Simplex 28m
    oof_sx, test_sx, w_sx = fit_nested_simplex(M28, Mt28, y, folds)
    save_verified("final_pruned_simplex_28m", "final_pruned_simplex_28m_submission.csv", oof_sx, test_sx, test_id, sample_ids, y)
    print(f"  simplex_28m max_sd={w_sx.std(0).max():.4f}", flush=True)

    # Fold-by-fold audit vs v11 (32m) and z30
    v11 = np.clip(np.load(OOF_DIR / "oof_nested_stack_v11.npy").astype(np.float64), 1e-6, 1 - 1e-6)
    z30 = np.clip(np.load(OOF_DIR / "oof_zero_orig_30m.npy").astype(np.float64), 1e-6, 1 - 1e-6)
    for lb, a, b in [
        ("p28 vs v11", oof_p28, v11),
        ("z26 vs z30", oof_z26, z30),
        ("p28 vs z26", oof_p28, oof_z26),
        ("p28 vs sx28", oof_p28, oof_sx),
    ]:
        aw = sum(roc_auc_score(y[vi], a[vi]) > roc_auc_score(y[vi], b[vi]) for _, vi in folds)
        lw = sum(log_loss(y[vi], np.clip(a[vi], 1e-6, 1 - 1e-6)) < log_loss(y[vi], np.clip(b[vi], 1e-6, 1 - 1e-6)) for _, vi in folds)
        r = np.corrcoef(a, b)[0, 1]
        print(f"  {lb:12s}: AUC={aw}/5 LL={lw}/5 dAUC={roc_auc_score(y,a)-roc_auc_score(y,b):+.6f} dLL={log_loss(y,a)-log_loss(y,b):+.6f} r={r:.6f}", flush=True)

    print("\n=== Pruned 28m Ridge Weights (C=0.01) ===")
    for i in np.argsort(-np.abs(c_p28.mean(0))):
        print(f"  {names_28[i]:20s} {c_p28[:,i].mean():+.4f} +- {c_p28[:,i].std():.4f}")
    print(f"Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
