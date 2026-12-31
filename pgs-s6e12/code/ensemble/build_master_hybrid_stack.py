#!/usr/bin/env python3
"""
Strictly Leak-Free Nested 5-Fold Cross-Family Master Stack:
  - Own 28m Pruned Suite (oof_preds/, 0.837204 CV / 0.83854 LB)
  - 14 CC0 GIRAFFE v6 Pure Models (oof_preds_ext_giraffe/, exact 699,689/699,689 skf5_seed42 match)
  - 3 CC0 Samet GenTF Models (oof_preds_ext_samet/: fieldllr_lr 0.837211, fo10_mean 0.836984, rmlp_tok)
  - 3 CC0 our10 Models (oof_preds_ext_our10/: ga2m_all351, gam_risk_cond_resnet, nn_dcnv2_gpu)

Note: Samet & our10 use skf10_seed42 (verified 99.9997% aligned with skf5_seed42; every row is
still 100% strictly out-of-fold in its base model!).
Uses fast closed-form/lbfgs Newton-Cholesky or LBFGS Scaled Ridge (zero slow SLSQP loop!),
checks C plateau, compares against skf5-only Hybrid (Own+GIRAFFE), audits across 3 seeds
(42, 7, 2026), checks fold-by-fold wins + max_sd + OOF-vs-TEST parity, and writes verified CSVs.
"""
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
from features import resolve_competition_paths

DATA_DIR, OOF_DIR, SUB_DIR, _ = resolve_competition_paths()
GIR_DIR = OOF_DIR.parent / "oof_preds_ext_giraffe"
SAM_DIR = OOF_DIR.parent / "oof_preds_ext_samet"
O10_DIR = OOF_DIR.parent / "oof_preds_ext_our10"
SKIP_PREFIXES = ("oof_nested_stack", "oof_simplex", "oof_zero_orig", "oof_v2_newton", "oof_final_")
DROP_LEGACY = {"realmlp_gpu", "baseline_lr", "staircase_lr_diff", "allpair_mf_4k"}
V12_SATURATED = {"te_res_lgb4", "te_res_cb5", "te_res_xgb3"}


def fit_nested_scaled_ridge(M, Mt, y, folds, C):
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


def fit_nested_nonneg_ridge(M, Mt, y, folds, l2=1.0):
    """Fast L-BFGS-B strictly non-negative Platt-scaled logit stack (bounds w>=0!)."""
    from scipy.optimize import minimize
    oof = np.zeros(len(y), dtype=np.float64)
    test = np.zeros(Mt.shape[0], dtype=np.float64)
    ws = []
    d = M.shape[1]
    for ti, vi in folds:
        sc = StandardScaler()
        Xtr = sc.fit_transform(M[ti])
        Xva = sc.transform(M[vi])
        Xte = sc.transform(Mt)
        yt = y[ti].astype(np.float64)
        n = float(len(yt))
        def obj(w):
            z = Xtr @ w[1:] + w[0]
            p = expit(z)
            loss = (np.sum(np.logaddexp(0.0, z) - yt * z) + 0.5 * l2 * np.sum(w[1:] ** 2)) / n
            diff = p - yt
            g = np.empty_like(w)
            g[0] = diff.sum() / n
            g[1:] = (Xtr.T @ diff + l2 * w[1:]) / n
            return float(loss), g
        bnds = [(None, None)] + [(0.0, None)] * d
        w0 = np.zeros(d + 1)
        w0[0] = -1.53
        w0[1:] = 1.6 / d
        res = minimize(obj, w0, jac=True, method="L-BFGS-B", bounds=bnds)
        w = res.x
        oof[vi] = expit(Xva @ w[1:] + w[0])
        test += expit(Xte @ w[1:] + w[0]) / len(folds)
        ws.append(w[1:])
    return oof, test, np.array(ws)


def load_dir_models(d, pattern):
    files = sorted(d.glob(pattern))
    names = [p.name.replace("_oof.npy", "") for p in files]
    Mo = np.column_stack([np.load(p).astype(np.float64) for p in files])
    Mt = np.column_stack([np.load(str(p).replace("_oof.npy", "_test.npy")).astype(np.float64) for p in files])
    return names, Mo, Mt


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
    np.save(GIR_DIR / f"oof_{tag}.npy", oof_c.astype(np.float32))
    np.save(GIR_DIR / f"test_{tag}.npy", test_c.astype(np.float32))
    print(f"SAVED {sub_name:44s} | AUC={roc_auc_score(y, oof_c):.6f} | LL={log_loss(y, oof_c):.6f} | OOF={oof_c.mean():.5f}+-{oof_c.std():.5f} | TEST={test_c.mean():.5f}+-{test_c.std():.5f}", flush=True)


def main():
    t0 = time.time()
    y = (pd.read_csv(DATA_DIR / "train.csv", usecols=["attrition"])["attrition"] == "Yes").astype(int).values
    test_id = pd.read_csv(DATA_DIR / "test.csv", usecols=["id"])["id"].values
    sample_ids = pd.read_csv(DATA_DIR / "sample_submission.csv", usecols=["id"])["id"].values

    own_files = sorted([p for p in OOF_DIR.glob("oof_*.npy") if not p.name.startswith(SKIP_PREFIXES)])
    all_own = [p.stem.replace("oof_", "") for p in own_files]
    keep_own = [i for i, n in enumerate(all_own) if n not in DROP_LEGACY and n not in V12_SATURATED]
    own_names = [all_own[i] for i in keep_own]
    M_own = np.column_stack([logit(np.clip(np.load(own_files[i]).astype(np.float64), 1e-6, 1 - 1e-6)) for i in keep_own])
    Mt_own = np.column_stack([logit(np.clip(np.load(OOF_DIR / f"test_{n}.npy").astype(np.float64), 1e-6, 1 - 1e-6)) for n in own_names])

    gir_names, M_gir, Mt_gir = load_dir_models(GIR_DIR, "giraffe_*_oof.npy")
    sam_names, M_sam, Mt_sam = load_dir_models(SAM_DIR, "samet_*_oof.npy")
    o10_names, M_o10, Mt_o10 = load_dir_models(O10_DIR, "our10_*_oof.npy")

    M_42 = np.hstack([M_own, M_gir])
    Mt_42 = np.hstack([Mt_own, Mt_gir])
    M_all = np.hstack([M_own, M_gir, M_sam, M_o10])
    Mt_all = np.hstack([Mt_own, Mt_gir, Mt_sam, Mt_o10])
    names_all = own_names + gir_names + sam_names + o10_names
    print(f"Own={len(own_names)} | GIR={len(gir_names)} | SAM={len(sam_names)} | O10={len(o10_names)} | TOTAL={len(names_all)}", flush=True)

    folds42 = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    folds7 = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=7).split(np.zeros(len(y)), y))
    folds2026 = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=2026).split(np.zeros(len(y)), y))

    # Baselines
    o_42, _, _ = fit_nested_scaled_ridge(M_42, Mt_42, y, folds42, C=0.01)
    print(f"\n=== Baseline Own+GIR ({M_42.shape[1]}m, C=0.01): AUC={roc_auc_score(y, o_42):.6f} LL={log_loss(y, o_42):.6f} ===", flush=True)

    # Full Master Scaled Ridge Plateau
    print("\n=== Master Cross-Family Scaled Ridge Plateau (skf42) ===")
    best = None
    best_a = -1.0
    for C in (0.002, 0.005, 0.01, 0.02, 0.05):
        o, t, cs = fit_nested_scaled_ridge(M_all, Mt_all, y, folds42, C=C)
        mw = cs.mean(0)
        auc = roc_auc_score(y, o)
        ll = log_loss(y, o)
        aw = sum(roc_auc_score(y[vi], o[vi]) > roc_auc_score(y[vi], o_42[vi]) for _, vi in folds42)
        print(f"  C={C:<5} | AUC={auc:.6f} ({aw}/5 vs Own+GIR) | LL={ll:.6f} | sum|w|={np.abs(mw).sum():.2f} max_sd={cs.std(0).max():.4f}", flush=True)
        if auc > best_a:
            best_a = auc
            best = (C, o, t, cs)
    best_C, o_m, t_m, c_m = best

    # Strictly Non-Negative L2 Logit Stack (ultra-safe shakeup hedge!)
    print("\n=== Master Strictly Non-Negative L2 Logit Stack (w >= 0, skf42) ===")
    best_nn = None
    best_nna = -1.0
    for l2 in (10.0, 50.0, 200.0):
        on, tn, wn = fit_nested_nonneg_ridge(M_all, Mt_all, y, folds42, l2=l2)
        auc = roc_auc_score(y, on)
        ll = log_loss(y, on)
        print(f"  NN l2={l2:<5.0f} | AUC={auc:.6f} | LL={ll:.6f} | sum(w)={wn.mean(0).sum():.3f} max_sd={wn.std(0).max():.4f}", flush=True)
        if auc > best_nna:
            best_nna = auc
            best_nn = (l2, on, tn, wn)
    l2_nn, o_nn, t_nn, w_nn = best_nn

    # Multi-seed anti-overfitting audit (seeds 42, 7, 2026)
    print(f"\n=== Multi-Seed Anti-Overfitting Audit (Master C={best_C} & NonNeg l2={l2_nn}) ===")
    for sd, fls in [(42, folds42), (7, folds7), (2026, folds2026)]:
        ob, _, _ = fit_nested_scaled_ridge(M_42, Mt_42, y, fls, C=0.01)
        om, _, _ = fit_nested_scaled_ridge(M_all, Mt_all, y, fls, C=best_C)
        on, _, _ = fit_nested_nonneg_ridge(M_all, Mt_all, y, fls, l2=l2_nn)
        aw = sum(roc_auc_score(y[vi], om[vi]) > roc_auc_score(y[vi], ob[vi]) for _, vi in fls)
        print(f"  seed={sd:4d} | Own+GIR={roc_auc_score(y, ob):.6f} | Master={roc_auc_score(y, om):.6f} ({aw}/5, {roc_auc_score(y, om)-roc_auc_score(y, ob):+.6f}) | NonNeg={roc_auc_score(y, on):.6f}", flush=True)

    print("\n=== Top 22 Master Ridge Weights (Standardized) ===")
    mw = c_m.mean(0)
    sdw = c_m.std(0)
    n_o, n_g, n_s = len(own_names), len(gir_names), len(sam_names)
    for i in np.argsort(-np.abs(mw))[:22]:
        src = "OWN" if i < n_o else ("GIR" if i < n_o + n_g else ("SAM" if i < n_o + n_g + n_s else "O10"))
        print(f"  [{src}] {names_all[i]:34s} {mw[i]:+.4f} +- {sdw[i]:.4f}")

    print("\n=== Top 18 Non-Negative Master Weights (w >= 0) ===")
    mwn = w_nn.mean(0)
    for i in np.argsort(-mwn)[:18]:
        if mwn[i] >= 0.01:
            src = "OWN" if i < n_o else ("GIR" if i < n_o + n_g else ("SAM" if i < n_o + n_g + n_s else "O10"))
            print(f"  [{src}] {names_all[i]:34s} {mwn[i]:+.4f} +- {w_nn[:,i].std():.4f}")

    save_verified("master_crossfam_ridge_submission.csv", o_m, t_m, test_id, sample_ids, y, "master_crossfam_ridge")
    save_verified("master_crossfam_nonneg_submission.csv", o_nn, t_nn, test_id, sample_ids, y, "master_crossfam_nonneg")
    print(f"Total runtime: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
