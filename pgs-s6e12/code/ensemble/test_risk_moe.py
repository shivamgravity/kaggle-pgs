#!/usr/bin/env python3
"""
Fast leak-free nested CV test of Risk-Conditional MoE / variance-aware gating
vs flat Ridge stacker on the pruned 28m OOF suite, verified across 2 outer CV seeds
(skf42 and skf7) to guard against overfitting to the fixed 5-fold split.
"""
import sys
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

DATA_DIR, OOF_DIR, _, _ = resolve_competition_paths()
SKIP_PREFIXES = ("oof_nested_stack", "oof_simplex", "oof_zero_orig", "oof_v2_newton", "oof_final_")
DROP_LEGACY = {"realmlp_gpu", "baseline_lr", "staircase_lr_diff", "allpair_mf_4k"}
V12_SATURATED = {"te_res_lgb4", "te_res_cb5", "te_res_xgb3"}

# Group definitions for low-DOF risk-conditional gating
def assign_groups(names):
    g_map = {}
    for i, n in enumerate(names):
        if "tabm" in n or "realmlp" in n:
            g = "nn"
        elif "stair" in n or "allpair" in n or "spline_gam" in n:
            g = "lin"
        elif "cb" in n:
            g = "cb"
        else:
            g = "tree"
        g_map.setdefault(g, []).append(i)
    return g_map


def eval_flat_ridge(M, y, folds, C=0.01):
    oof = np.zeros(len(y), dtype=np.float64)
    for ti, vi in folds:
        lr = LogisticRegression(C=C, solver="lbfgs", max_iter=1000).fit(M[ti], y[ti])
        oof[vi] = lr.predict_proba(M[vi])[:, 1]
    return oof


def eval_risk_gated(M, names, y, folds, C=0.01, gate_lam=5.0, use_disp=True):
    """
    Strictly nested 2-stage low-DOF Risk-Conditional residual gate on top of flat Ridge:
    Stage 1 (inner fold): fit flat Ridge z0 + family-mean logits (tree/cb/nn/lin)
    Stage 2 (same inner fold): fit regularized logit correction using ONLY:
      g_r = sigmoid(1.5 * (expit(z0) - 0.2))  [upper-risk gate, 0 tuned cutoffs]
      d_k = (mean_family_k - mean_all) * g_r
      optional: (family_std) * g_r
    """
    g_map = assign_groups(names)
    g_keys = sorted(g_map.keys())
    oof = np.zeros(len(y), dtype=np.float64)
    for ti, vi in folds:
        # Inner 3-fold OOF of flat Ridge for unbiased z0 on train
        skf_in = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=777).split(np.zeros(len(ti)), y[ti]))
        z0_tr = np.zeros(len(ti), dtype=np.float64)
        for iti, ivi in skf_in:
            lri = LogisticRegression(C=C, solver="lbfgs", max_iter=1000).fit(M[ti][iti], y[ti][iti])
            z0_tr[ivi] = lri.decision_function(M[ti][ivi])
        lr_full = LogisticRegression(C=C, solver="lbfgs", max_iter=1000).fit(M[ti], y[ti])
        z0_va = lr_full.decision_function(M[vi])

        def build_phi(X, z0):
            r = expit(z0)
            g = expit(1.5 * (r - 0.2))
            fmeans = np.column_stack([X[:, g_map[k]].mean(axis=1) for k in g_keys])
            fref = fmeans.mean(axis=1, keepdims=True)
            feats = [fmeans - fref, (fmeans - fref) * g[:, None]]
            if use_disp:
                disp = fmeans.std(axis=1, keepdims=True)
                feats.append(disp * g[:, None])
                feats.append(g[:, None] * (r[:, None] - 0.18))
            return np.hstack(feats)

        P_tr = build_phi(M[ti], z0_tr)
        P_va = build_phi(M[vi], z0_va)
        mu = P_tr.mean(0)
        sd = P_tr.std(0) + 1e-6
        P_tr_s = (P_tr - mu) / sd
        P_va_s = (P_va - mu) / sd

        yt = y[ti].astype(np.float64)
        n = float(len(yt))
        def obj(w):
            z = z0_tr + P_tr_s @ w[1:] + w[0]
            p = expit(z)
            loss = (np.sum(np.logaddexp(0.0, z) - yt * z) + 0.5 * gate_lam * np.sum(w[1:] ** 2)) / n
            diff = p - yt
            grad = np.empty_like(w)
            grad[0] = diff.sum() / n
            grad[1:] = (P_tr_s.T @ diff + gate_lam * w[1:]) / n
            return float(loss), grad

        res = minimize(obj, np.zeros(1 + P_tr_s.shape[1]), jac=True, method="L-BFGS-B")
        oof[vi] = expit(z0_va + P_va_s @ res.x[1:] + res.x[0])
    return oof


def eval_per_group_risk_interactions(M, names, y, folds, C=0.01, lam=500.0):
    """Add smooth sigmoid(z0)-gated deviations for each model family in a single penalized fit."""
    oof = np.zeros(len(y), dtype=np.float64)
    g_map = assign_groups(names)
    g_keys = sorted(g_map.keys())
    for ti, vi in folds:
        lr = LogisticRegression(C=C, solver="lbfgs", max_iter=1000).fit(M[ti], y[ti])
        z_tr = lr.decision_function(M[ti])
        z_va = lr.decision_function(M[vi])
        # Smooth quadratic/hinge risk basis on centered model predictions
        fm_tr = np.column_stack([M[ti][:, g_map[k]].mean(axis=1) for k in g_keys])
        fm_va = np.column_stack([M[vi][:, g_map[k]].mean(axis=1) for k in g_keys])
        def basis(fm, z):
            zc = z - z_tr.mean()
            d = fm - fm.mean(axis=1, keepdims=True)
            return np.hstack([d * zc[:, None], d * (zc[:, None] ** 2), (fm.std(1, keepdims=True) ** 2)])
        B_tr, B_va = basis(fm_tr, z_tr), basis(fm_va, z_va)
        sd = B_tr.std(0) + 1e-6
        B_tr = (B_tr - B_tr.mean(0)) / sd
        B_va = (B_va - B_tr.mean(0)) / sd  # note B_tr already centered, keep clean
        X_tr = np.hstack([M[ti], B_tr])
        X_va = np.hstack([M[vi], B_va])
        lr2 = LogisticRegression(C=C, solver="lbfgs", max_iter=1000).fit(X_tr, y[ti])
        oof[vi] = lr2.predict_proba(X_va)[:, 1]
    return oof


def main():
    y = (pd.read_csv(DATA_DIR / "train.csv", usecols=["attrition"])["attrition"] == "Yes").astype(int).values
    files = sorted([p for p in OOF_DIR.glob("oof_*.npy") if not p.name.startswith(SKIP_PREFIXES)])
    all_names = [p.stem.replace("oof_", "") for p in files]
    keep = [i for i, n in enumerate(all_names) if n not in DROP_LEGACY and n not in V12_SATURATED]
    names = [all_names[i] for i in keep]
    M = np.column_stack([logit(np.clip(np.load(files[i]).astype(np.float64), 1e-6, 1 - 1e-6)) for i in keep])
    print("Loaded", len(names), "models; groups:", {k: len(v) for k, v in assign_groups(names).items()})

    for seed in [42, 7, 2026]:
        folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
        base = eval_flat_ridge(M, y, folds, C=0.01)
        b_auc, b_ll = roc_auc_score(y, base), log_loss(y, base)
        print(f"\n=== Seed={seed} | Flat Ridge C=0.01: AUC={b_auc:.6f} LL={b_ll:.6f} ===")
        for lam in [10.0, 50.0, 200.0, 1000.0]:
            for disp in [False, True]:
                o = eval_risk_gated(M, names, y, folds, C=0.01, gate_lam=lam, use_disp=disp)
                aw = sum(roc_auc_score(y[vi], o[vi]) > roc_auc_score(y[vi], base[vi]) for _, vi in folds)
                lw = sum(log_loss(y[vi], o[vi]) < log_loss(y[vi], base[vi]) for _, vi in folds)
                print(f"  RiskMoE lam={lam:<6.0f} disp={str(disp):5s} | dAUC={roc_auc_score(y,o)-b_auc:+.6f} ({aw}/5) | dLL={log_loss(y,o)-b_ll:+.6f} ({lw}/5)")

    # Quick check of per-decile calibration / AUC improvement on skf42
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    base = eval_flat_ridge(M, y, folds, C=0.01)
    # Also test temperature/spline post-check? No, AUC is monotonic; only non-monotonic/group-dependent helps.
    print("\nCalibration check (Flat Ridge 28m, skf42) by decile:")
    q = pd.qcut(base, 10, labels=False)
    for d in range(10):
        m = q == d
        print(f"  D{d+1:2d}: n={m.sum():5d} mean_p={base[m].mean():.5f} mean_y={y[m].mean():.5f} diff={y[m].mean()-base[m].mean():+.5f}")


if __name__ == "__main__":
    main()
