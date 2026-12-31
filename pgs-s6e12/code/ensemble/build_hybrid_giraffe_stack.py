#!/usr/bin/env python3
"""
Strictly Leak-Free Nested 5-Fold Cross-Family Stack:
  Our Pure Own 28m Pruned Suite (oof_preds/, 0.837204 CV / 0.83854 LB)
  + 12 CC0-1.0 Orthogonal GIRAFFE Models (oof_preds_ext_giraffe/, exact 699,689/699,689 fold match!)

Fail-closed engineering:
- Re-calibrates giraffe_halnet_v2 (z-score) & giraffe_k60_manifold_cat (2x logit) strictly INSIDE each fold!
- Compares Flat Ridge (C plateau), Pure Non-Negative Simplex, and Risk-Conditional MoE.
- Audits across THREE outer CV seeds (42, 7, 2026) to prove gains are NOT overfitting skf42.
- Verifies OOF-vs-TEST parity, zero NaNs, exact row count, and atomic CSV write.
- Keeps external GIRAFFE files strictly isolated in oof_preds_ext_giraffe/ (never mutates oof_preds/).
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
from sklearn.preprocessing import StandardScaler

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
from features import resolve_competition_paths

DATA_DIR, OOF_DIR, SUB_DIR, _ = resolve_competition_paths()
EXT_DIR = OOF_DIR.parent / "oof_preds_ext_giraffe"
SKIP_PREFIXES = ("oof_nested_stack", "oof_simplex", "oof_zero_orig", "oof_v2_newton", "oof_final_")
DROP_LEGACY = {"realmlp_gpu", "baseline_lr", "staircase_lr_diff", "allpair_mf_4k"}
V12_SATURATED = {"te_res_lgb4", "te_res_cb5", "te_res_xgb3"}


def fit_nested_ridge_scaled(M, Mt, y, folds, C):
    """Standardizes every model column inside each fold -> handles 2x logit & z-score cleanly!"""
    oof = np.zeros(len(y), dtype=np.float64)
    test = np.zeros(Mt.shape[0], dtype=np.float64)
    coefs = []
    for ti, vi in folds:
        sc = StandardScaler()
        Xtr = sc.fit_transform(M[ti])
        Xva = sc.transform(M[vi])
        Xte = sc.transform(Mt)
        lr = LogisticRegression(C=C, solver="lbfgs", max_iter=1000).fit(Xtr, y[ti])
        oof[vi] = lr.predict_proba(Xva)[:, 1]
        test += lr.predict_proba(Xte)[:, 1] / len(folds)
        coefs.append(lr.coef_[0])
    return oof, test, np.array(coefs)


def fit_nested_ridge_raw(M, Mt, y, folds, C):
    oof = np.zeros(len(y), dtype=np.float64)
    test = np.zeros(Mt.shape[0], dtype=np.float64)
    coefs = []
    for ti, vi in folds:
        lr = LogisticRegression(C=C, solver="lbfgs", max_iter=1000).fit(M[ti], y[ti])
        oof[vi] = lr.predict_proba(M[vi])[:, 1]
        test += lr.predict_proba(Mt)[:, 1] / len(folds)
        coefs.append(lr.coef_[0])
    return oof, test, np.array(coefs)


def fit_nested_simplex_cal(M, Mt, y, folds):
    """Pre-calibrates each column via univariate 1D LogisticRegression strictly inside ti!"""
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
        # Univariate Platt calibration per member inside training fold (handles z-score & 2x logit!)
        Xtr = np.empty_like(M[ti])
        Xva = np.empty_like(M[vi])
        Xte = np.empty_like(Mt)
        for j in range(d_m):
            c1 = LogisticRegression(C=1e4, solver="lbfgs").fit(M[ti][:, j:j+1], y[ti])
            Xtr[:, j] = c1.decision_function(M[ti][:, j:j+1])
            Xva[:, j] = c1.decision_function(M[vi][:, j:j+1])
            Xte[:, j] = c1.decision_function(Mt[:, j:j+1])
        res = minimize(
            lg, np.ones(d_m) / d_m, args=(Xtr, y[ti].astype(np.float64)), jac=True,
            method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 250, "ftol": 1e-10},
        )
        w = np.clip(res.x, 0.0, 1.0)
        w /= w.sum()
        oof[vi] = expit(Xva @ w)
        test += expit(Xte @ w) / len(folds)
        ws.append(w)
    return oof, test, np.array(ws)


def fit_nested_risk_moe(M_own, M_gir, Mt_own, Mt_gir, y, folds, C=0.005, gate_lam=50.0):
    """
    Ultra-low-DOF 2-family Risk-Conditional MoE:
    - Stage 1 (inner 3-fold): flat scaled Ridge on full (own + giraffe) -> z0
    - Stage 2: smooth upper-risk gate sigmoid(1.5*(expit(z0)-0.2)) modulating
      ONLY (mean_giraffe_gen - mean_own_trees) and model disagreement!
    """
    M = np.hstack([M_own, M_gir])
    Mt = np.hstack([Mt_own, Mt_gir])
    oof = np.zeros(len(y), dtype=np.float64)
    test = np.zeros(Mt.shape[0], dtype=np.float64)
    n_o = M_own.shape[1]
    for ti, vi in folds:
        sc = StandardScaler()
        Xtr_all = sc.fit_transform(M[ti])
        Xva_all = sc.transform(M[vi])
        Xte_all = sc.transform(Mt)
        skf_in = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=777).split(np.zeros(len(ti)), y[ti]))
        z0_tr = np.zeros(len(ti), dtype=np.float64)
        for iti, ivi in skf_in:
            lri = LogisticRegression(C=C, solver="lbfgs", max_iter=1000).fit(Xtr_all[iti], y[ti][iti])
            z0_tr[ivi] = lri.decision_function(Xtr_all[ivi])
        lr_full = LogisticRegression(C=C, solver="lbfgs", max_iter=1000).fit(Xtr_all, y[ti])
        z0_va = lr_full.decision_function(Xva_all)
        z0_te = lr_full.decision_function(Xte_all)

        def phi(X, z0):
            r = expit(z0)
            g = expit(1.5 * (r - 0.2))
            mo = X[:, :n_o].mean(axis=1)
            mg = X[:, n_o:].mean(axis=1)
            d = mg - mo
            sd = X[:, n_o:].std(axis=1)
            return np.column_stack([d, d * g, d * (r - 0.18), sd * g, np.abs(d) * g])

        P_tr, P_va, P_te = phi(Xtr_all, z0_tr), phi(Xva_all, z0_va), phi(Xte_all, z0_te)
        mu, sd = P_tr.mean(0), P_tr.std(0) + 1e-6
        P_tr = (P_tr - mu) / sd
        P_va = (P_va - mu) / sd
        P_te = (P_te - mu) / sd
        yt = y[ti].astype(np.float64)
        n = float(len(yt))
        def obj(w):
            z = z0_tr + P_tr @ w[1:] + w[0]
            p = expit(z)
            loss = (np.sum(np.logaddexp(0.0, z) - yt * z) + 0.5 * gate_lam * np.sum(w[1:] ** 2)) / n
            diff = p - yt
            grad = np.empty_like(w)
            grad[0] = diff.sum() / n
            grad[1:] = (P_tr.T @ diff + gate_lam * w[1:]) / n
            return float(loss), grad
        res = minimize(obj, np.zeros(1 + P_tr.shape[1]), jac=True, method="L-BFGS-B")
        oof[vi] = expit(z0_va + P_va @ res.x[1:] + res.x[0])
        test += expit(z0_te + P_te @ res.x[1:] + res.x[0]) / len(folds)
    return oof, test


def save_verified(sub_name, oof, test, test_id, sample_ids, y, tag):
    oof_c = np.clip(oof, 1e-6, 1.0 - 1e-6)
    test_c = np.clip(test, 1e-6, 1.0 - 1e-6)
    assert len(oof_c) == len(y) and len(test_c) == len(test_id)
    assert np.isfinite(oof_c).all() and np.isfinite(test_c).all()
    assert (test_id == sample_ids).all()
    sub = pd.DataFrame({"id": test_id, "attrition": test_c})
    assert sub.isna().sum().sum() == 0 and len(sub) == 299867
    tmp = SUB_DIR / f".{sub_name}.tmp"
    out = SUB_DIR / sub_name
    sub.to_csv(tmp, index=False)
    tmp.replace(out)
    # Save isolated in EXT_DIR (never mix into pure own oof_preds/)
    np.save(EXT_DIR / f"oof_{tag}.npy", oof_c.astype(np.float32))
    np.save(EXT_DIR / f"test_{tag}.npy", test_c.astype(np.float32))
    print(f"SAVED {sub_name:44s} | AUC={roc_auc_score(y, oof_c):.6f} | LL={log_loss(y, oof_c):.6f} | OOF={oof_c.mean():.5f}+-{oof_c.std():.5f} | TEST={test_c.mean():.5f}+-{test_c.std():.5f}", flush=True)


def main():
    t0 = time.time()
    y = (pd.read_csv(DATA_DIR / "train.csv", usecols=["attrition"])["attrition"] == "Yes").astype(int).values
    test_id = pd.read_csv(DATA_DIR / "test.csv", usecols=["id"])["id"].values
    sample_ids = pd.read_csv(DATA_DIR / "sample_submission.csv", usecols=["id"])["id"].values

    # Load pure own 28m
    own_files = sorted([p for p in OOF_DIR.glob("oof_*.npy") if not p.name.startswith(SKIP_PREFIXES)])
    all_own = [p.stem.replace("oof_", "") for p in own_files]
    keep_own = [i for i, n in enumerate(all_own) if n not in DROP_LEGACY and n not in V12_SATURATED]
    own_names = [all_own[i] for i in keep_own]
    M_own = np.column_stack([logit(np.clip(np.load(own_files[i]).astype(np.float64), 1e-6, 1 - 1e-6)) for i in keep_own])
    Mt_own = np.column_stack([logit(np.clip(np.load(OOF_DIR / f"test_{n}.npy").astype(np.float64), 1e-6, 1 - 1e-6)) for n in own_names])

    # Load 12 CC0 GIRAFFE models (isolated, already logits / scaled)
    ext_files = sorted([p for p in EXT_DIR.glob("giraffe_*_oof.npy")])
    gir_names = [p.name.replace("_oof.npy", "") for p in ext_files]
    M_gir = np.column_stack([np.load(p).astype(np.float64) for p in ext_files])
    Mt_gir = np.column_stack([np.load(str(p).replace("_oof.npy", "_test.npy")).astype(np.float64) for p in ext_files])

    # Also build zero-orig own subset (26m)
    z_idx = [i for i, n in enumerate(own_names) if not n.startswith("orig_te_")]
    M_all = np.hstack([M_own, M_gir])
    Mt_all = np.hstack([Mt_own, Mt_gir])
    all_names = own_names + gir_names
    print(f"Own={len(own_names)}m | GIRAFFE={len(gir_names)}m | Hybrid={len(all_names)}m", flush=True)

    folds42 = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    folds7 = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=7).split(np.zeros(len(y)), y))
    folds2026 = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=2026).split(np.zeros(len(y)), y))

    # Baselines on skf42
    o_own, _, _ = fit_nested_ridge_raw(M_own, Mt_own, y, folds42, C=0.01)
    o_gir, t_gir, cg = fit_nested_ridge_scaled(M_gir, Mt_gir, y, folds42, C=0.01)
    print(f"\n=== Baselines (skf42) ===")
    print(f"  Own 28m Ridge(0.01)    : AUC={roc_auc_score(y, o_own):.6f} LL={log_loss(y, o_own):.6f}")
    print(f"  GIRAFFE 12m Scaled(0.01): AUC={roc_auc_score(y, o_gir):.6f} LL={log_loss(y, o_gir):.6f} max_sd={cg.std(0).max():.4f}")

    # Hybrid 40m Scaled Ridge plateau sweep
    print("\n=== Hybrid 40m (Own 28m + GIRAFFE 12m) Scaled Ridge Plateau (skf42) ===")
    best_hyb = None
    best_auc = -1.0
    for C in (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02):
        o, t, cs = fit_nested_ridge_scaled(M_all, Mt_all, y, folds42, C=C)
        mw = cs.mean(0)
        auc = roc_auc_score(y, o)
        ll = log_loss(y, o)
        aw = sum(roc_auc_score(y[vi], o[vi]) > roc_auc_score(y[vi], o_own[vi]) for _, vi in folds42)
        print(f"  C={C:<6} | AUC={auc:.6f} ({aw}/5 vs own) | dAUC_gir={auc-roc_auc_score(y, o_gir):+.6f} | LL={ll:.6f} | sum|w|={np.abs(mw).sum():.2f} max_sd={cs.std(0).max():.4f}", flush=True)
        if auc > best_auc:
            best_auc = auc
            best_hyb = (C, o, t, cs)

    best_C, o_hyb, t_hyb, c_hyb = best_hyb
    # Also check Simplex 40m
    o_sx, t_sx, w_sx = fit_nested_simplex_cal(M_all, Mt_all, y, folds42)
    print(f"\n=== Hybrid 40m Calibrated Simplex (skf42) ===")
    print(f"  Simplex 40m | AUC={roc_auc_score(y, o_sx):.6f} | LL={log_loss(y, o_sx):.6f} | max_sd={w_sx.std(0).max():.4f} | own_sum={w_sx.mean(0)[:len(own_names)].sum():.3f} gir_sum={w_sx.mean(0)[len(own_names):].sum():.3f}", flush=True)

    # Multi-seed anti-overfitting check (seeds 42, 7, 2026)!
    print(f"\n=== Multi-Seed Anti-Overfitting Audit (C={best_C}) ===")
    for sd, fls in [(42, folds42), (7, folds7), (2026, folds2026)]:
        oo, _, _ = fit_nested_ridge_raw(M_own, Mt_own, y, fls, C=0.01)
        og, _, _ = fit_nested_ridge_scaled(M_gir, Mt_gir, y, fls, C=0.01)
        oh, _, _ = fit_nested_ridge_scaled(M_all, Mt_all, y, fls, C=best_C)
        aw_o = sum(roc_auc_score(y[vi], oh[vi]) > roc_auc_score(y[vi], oo[vi]) for _, vi in fls)
        aw_g = sum(roc_auc_score(y[vi], oh[vi]) > roc_auc_score(y[vi], og[vi]) for _, vi in fls)
        print(f"  seed={sd:4d} | own={roc_auc_score(y, oo):.6f} gir={roc_auc_score(y, og):.6f} hyb={roc_auc_score(y, oh):.6f} | vs_own={aw_o}/5 ({roc_auc_score(y, oh)-roc_auc_score(y, oo):+.6f}) | vs_gir={aw_g}/5 ({roc_auc_score(y, oh)-roc_auc_score(y, og):+.6f})", flush=True)

    # Risk-MoE test on Hybrid 40m (skf42 & skf7)
    print(f"\n=== Risk-Conditional MoE on Hybrid 40m (C={best_C}, lam=50) ===")
    for sd, fls in [(42, folds42), (7, folds7)]:
        oh, _, _ = fit_nested_ridge_scaled(M_all, Mt_all, y, fls, C=best_C)
        om, _ = fit_nested_risk_moe(M_own, M_gir, Mt_own, Mt_gir, y, fls, C=best_C, gate_lam=50.0)
        aw = sum(roc_auc_score(y[vi], om[vi]) > roc_auc_score(y[vi], oh[vi]) for _, vi in fls)
        lw = sum(log_loss(y[vi], om[vi]) < log_loss(y[vi], oh[vi]) for _, vi in fls)
        print(f"  seed={sd:4d} | dAUC={roc_auc_score(y, om)-roc_auc_score(y, oh):+.6f} ({aw}/5) | dLL={log_loss(y, om)-log_loss(y, oh):+.6f} ({lw}/5)", flush=True)

    print("\n=== Top Hybrid 40m Weights (Standardized Scale) ===")
    mw = c_hyb.mean(0)
    sdw = c_hyb.std(0)
    for i in np.argsort(-np.abs(mw))[:20]:
        src = "GIR" if i >= len(own_names) else "OWN"
        print(f"  [{src}] {all_names[i]:34s} {mw[i]:+.4f} +- {sdw[i]:.4f}")

    print("\n=== Simplex 40m Top Weights ===")
    mws = w_sx.mean(0)
    for i in np.argsort(-mws)[:18]:
        if mws[i] >= 0.005:
            src = "GIR" if i >= len(own_names) else "OWN"
            print(f"  [{src}] {all_names[i]:34s} {mws[i]*100:5.2f}% +- {w_sx[:,i].std()*100:.2f}%")

    # Save verified hybrid submissions
    save_verified("hybrid_own28_gir12_ridge_submission.csv", o_hyb, t_hyb, test_id, sample_ids, y, "hybrid_own28_gir12_ridge")
    save_verified("hybrid_own28_gir12_simplex_submission.csv", o_sx, t_sx, test_id, sample_ids, y, "hybrid_own28_gir12_simplex")
    print(f"Total runtime: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
