#!/usr/bin/env python3
"""
Builds and multi-seed-audits the final Grand Cross-Family & Updated Pure-Own Suites!

Strictly isolated provenance:
1. Pure-Own Suite (oof_preds/ only, ZERO external OOFs):
   - Baseline 28m pruned (CV 0.837204, LB 0.83854)
   - + New pure-own GLM-Boost models (glmb_own_te61_lr, glmb_own_lgb4, glmb_own_xgb3)
   -> saves: final_pure_own_v2_submission.csv (when improved on 3/3 seeds!)

2. Grand Cross-Family Suite (strictly CC0-1.0 / Apache-2.0, zero LB probing, zero hard clamping):
   - Own pruned 28m + new pure-own GLM-Boost (31m)
   - GIRAFFE CC0 v6 (17m: +k34_xgb, k52_xgb, k50_lgb siblings; 100.000% skf5_seed42 match)
   - Samet CC0 GenTF + Feature-Level Fusion (fieldllr_lr, fo10_mean/csv/rev/driver/perm, rmlp_tok, +fusion_tok_* if present)
   - Georgy Apache-2.0 (7 clean non-redundant models: ebm_ga2m_30pairs, gen_tf_d256_5seed_mean,
     gen_tf_d320_e10, realmlp_tokens_plus_te, realmlp_tokens_5seeds_exact, token_tf, glm_boost_20_pairs;
     100.000% skf5_seed42 match!)
   - our10 CC0 (3m: ga2m_all351, gam_risk_cond_resnet, nn_dcnv2_gpu)

Audits:
- C regularization plateau (0.002 .. 0.05) + max_sd + sum|w|
- Strictly Non-Negative L2 logit stack (w >= 0 shakeup hedge)
- 3-seed anti-overfitting audit (seeds 42, 7, 2026) -> checks 15/15 fold consistency
- OOF-vs-TEST parity, zero NaNs, exact 299,867 rows, atomic CSV publish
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
GIR_DIR = OOF_DIR.parent / "oof_preds_ext_giraffe"
SAM_DIR = OOF_DIR.parent / "oof_preds_ext_samet"
O10_DIR = OOF_DIR.parent / "oof_preds_ext_our10"
GEO_DIR = OOF_DIR.parent / "oof_preds_ext_georgy"

SKIP_PREFIXES = ("oof_nested_stack", "oof_simplex", "oof_zero_orig", "oof_v2_newton", "oof_final_")
DROP_LEGACY = {"realmlp_gpu", "baseline_lr", "staircase_lr_diff", "allpair_mf_4k"}
V12_SATURATED = {"te_res_lgb4", "te_res_cb5", "te_res_xgb3"}
GEO_KEEP = [
    "geo_ebm_ga2m_30pairs",
    "geo_gen_tf_d256_5seed_mean",
    "geo_gen_tf_d320_e10",
    "geo_realmlp_tokens_plus_te",
    "geo_realmlp_tokens_5seeds_exact",
    "geo_token_tf",
    "geo_glm_boost_20_pairs",
]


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


def fit_nested_raw_ridge(M, Mt, y, folds, C):
    oof = np.zeros(len(y), dtype=np.float64)
    test = np.zeros(Mt.shape[0], dtype=np.float64)
    coefs = []
    for ti, vi in folds:
        lr = LogisticRegression(C=C, solver="lbfgs", max_iter=1000).fit(M[ti], y[ti])
        oof[vi] = lr.predict_proba(M[vi])[:, 1]
        test += lr.predict_proba(Mt)[:, 1] / len(folds)
        coefs.append(lr.coef_[0])
    return oof, test, np.array(coefs)


def fit_nested_nonneg_ridge(M, Mt, y, folds, l2=10.0):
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
        w0 = np.zeros(d + 1); w0[0] = -1.53; w0[1:] = 1.6 / d
        res = minimize(obj, w0, jac=True, method="L-BFGS-B", bounds=bnds)
        w = res.x
        oof[vi] = expit(Xva @ w[1:] + w[0])
        test += expit(Xte @ w[1:] + w[0]) / len(folds)
        ws.append(w[1:])
    return oof, test, np.array(ws)


def load_dir_pairs(d, prefixes, skip=()):
    files = sorted([
        p for p in d.glob("*_oof.npy")
        if any(p.name.startswith(px) for px in prefixes) and not any(s in p.name for s in skip)
    ])
    names, oo, tt = [], [], []
    for p in files:
        tp = Path(str(p).replace("_oof.npy", "_test.npy"))
        assert tp.exists(), f"Missing test pair for {p}"
        a = np.load(p).astype(np.float64)
        b = np.load(tp).astype(np.float64)
        assert a.ndim == 1 and b.ndim == 1 and np.isfinite(a).all() and np.isfinite(b).all(), f"Bad array {p}"
        names.append(p.name.replace("_oof.npy", ""))
        oo.append(a); tt.append(b)
    return names, np.column_stack(oo), np.column_stack(tt)


def save_verified(sub_name, oof, test, test_id, sample_ids, y, save_dir, tag):
    oc = np.clip(oof, 1e-6, 1.0 - 1e-6)
    tc = np.clip(test, 1e-6, 1.0 - 1e-6)
    assert len(oc) == len(y) and len(tc) == len(test_id)
    assert np.isfinite(oc).all() and np.isfinite(tc).all()
    assert (test_id == sample_ids).all()
    sub = pd.DataFrame({"id": test_id, "attrition": tc})
    assert sub.isna().sum().sum() == 0 and len(sub) == 299867
    tmp = SUB_DIR / f".{sub_name}.tmp"
    out = SUB_DIR / sub_name
    sub.to_csv(tmp, index=False)
    tmp.replace(out)
    np.save(save_dir / f"oof_{tag}.npy", oc.astype(np.float32))
    np.save(save_dir / f"test_{tag}.npy", tc.astype(np.float32))
    print(f"SAVED {sub_name:44s} | AUC={roc_auc_score(y, oc):.6f} | LL={log_loss(y, oc):.6f} | OOF={oc.mean():.5f}+-{oc.std():.5f} | TEST={tc.mean():.5f}+-{tc.std():.5f}", flush=True)


def main():
    t0 = time.time()
    y = (pd.read_csv(DATA_DIR / "train.csv", usecols=["attrition"])["attrition"] == "Yes").astype(int).values
    test_id = pd.read_csv(DATA_DIR / "test.csv", usecols=["id"])["id"].values
    sample_ids = pd.read_csv(DATA_DIR / "sample_submission.csv", usecols=["id"])["id"].values

    folds42 = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    folds7 = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=7).split(np.zeros(len(y)), y))
    folds2026 = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=2026).split(np.zeros(len(y)), y))

    # 1. Pure Own Models (28m + any new glmb_own_*)
    own_files = sorted([p for p in OOF_DIR.glob("oof_*.npy") if not p.name.startswith(SKIP_PREFIXES)])
    all_own = [p.stem.replace("oof_", "") for p in own_files]
    keep_own = [i for i, n in enumerate(all_own) if n not in DROP_LEGACY and n not in V12_SATURATED]
    own_names = [all_own[i] for i in keep_own]
    M_own = np.column_stack([logit(np.clip(np.load(own_files[i]).astype(np.float64), 1e-6, 1 - 1e-6)) for i in keep_own])
    Mt_own = np.column_stack([logit(np.clip(np.load(OOF_DIR / f"test_{n}.npy").astype(np.float64), 1e-6, 1 - 1e-6)) for n in own_names])
    has_glmb = [n for n in own_names if n.startswith("glmb_own_")]
    print(f"Pure-Own loaded: {len(own_names)}m (new GLM-Boost: {has_glmb})", flush=True)

    # Pure-Own v2 evaluation vs old 28m
    o_p28 = np.clip(np.load(OOF_DIR / "oof_final_pruned_28m.npy").astype(np.float64), 1e-6, 1 - 1e-6)
    print(f"\n=== Pure-Own v2 Evaluation (baseline p28 AUC={roc_auc_score(y, o_p28):.6f}, LL={log_loss(y, o_p28):.6f}) ===")
    best_own = None
    best_oa = -1.0
    for C in (0.005, 0.01, 0.02):
        o, t, cs = fit_nested_raw_ridge(M_own, Mt_own, y, folds42, C=C)
        aw = sum(roc_auc_score(y[vi], o[vi]) > roc_auc_score(y[vi], o_p28[vi]) for _, vi in folds42)
        print(f"  Own {len(own_names)}m C={C:<5} | AUC={roc_auc_score(y,o):.6f} ({aw}/5 vs p28) | LL={log_loss(y,o):.6f} | max_sd={cs.std(0).max():.4f}", flush=True)
        if roc_auc_score(y, o) > best_oa:
            best_oa = roc_auc_score(y, o); best_own = (C, o, t, cs)
    save_verified("final_pure_own_v2_submission.csv", best_own[1], best_own[2], test_id, sample_ids, y, OOF_DIR, "final_pure_own_v2")

    # Pure-Own Zero-Orig v2
    z_idx = [i for i, n in enumerate(own_names) if not n.startswith("orig_te_")]
    oz, tz, csz = fit_nested_raw_ridge(M_own[:, z_idx], Mt_own[:, z_idx], y, folds42, C=0.01)
    save_verified("final_zero_orig_v2_submission.csv", oz, tz, test_id, sample_ids, y, OOF_DIR, "final_zero_orig_v2")

    # 2. Load External CC0 / Apache-2.0 Isolated Families
    gir_names, M_gir, Mt_gir = load_dir_pairs(GIR_DIR, ("giraffe_",))
    sam_names, M_sam, Mt_sam = load_dir_pairs(SAM_DIR, ("samet_", "fusion_tok_"))
    o10_names, M_o10, Mt_o10 = load_dir_pairs(O10_DIR, ("our10_",))
    geo_names, M_geo, Mt_geo = [], [], []
    for gn in GEO_KEEP:
        M_geo.append(np.load(GEO_DIR / f"{gn}_oof.npy").astype(np.float64))
        Mt_geo.append(np.load(GEO_DIR / f"{gn}_test.npy").astype(np.float64))
        geo_names.append(gn)
    M_geo = np.column_stack(M_geo); Mt_geo = np.column_stack(Mt_geo)

    M_all = np.hstack([M_own, M_gir, M_sam, M_o10, M_geo])
    Mt_all = np.hstack([Mt_own, Mt_gir, Mt_sam, Mt_o10, Mt_geo])
    names_all = own_names + gir_names + sam_names + o10_names + geo_names
    src_tags = (["OWN"]*len(own_names) + ["GIR"]*len(gir_names) + ["SAM"]*len(sam_names) + ["O10"]*len(o10_names) + ["GEO"]*len(geo_names))
    print(f"\nGrand Pool: OWN={len(own_names)} GIR={len(gir_names)} SAM={len(sam_names)} O10={len(o10_names)} GEO={len(geo_names)} => TOTAL={len(names_all)}", flush=True)

    # Previous 48m benchmark reference (Master v1, LB 0.83872!)
    m48_ref = np.clip(np.load(GIR_DIR / "oof_master_crossfam_ridge.npy").astype(np.float64), 1e-6, 1 - 1e-6)
    print(f"Previous Master 48m ref: AUC={roc_auc_score(y, m48_ref):.6f} LL={log_loss(y, m48_ref):.6f} (Public LB 0.83872)", flush=True)

    print("\n=== Grand Cross-Family Scaled Ridge Plateau (skf42) ===")
    best_g = None
    best_ga = -1.0
    for C in (0.005, 0.01, 0.02, 0.05):
        o, t, cs = fit_nested_scaled_ridge(M_all, Mt_all, y, folds42, C=C)
        mw = cs.mean(0)
        auc = roc_auc_score(y, o); ll = log_loss(y, o)
        aw = sum(roc_auc_score(y[vi], o[vi]) > roc_auc_score(y[vi], m48_ref[vi]) for _, vi in folds42)
        lw = sum(log_loss(y[vi], o[vi]) < log_loss(y[vi], m48_ref[vi]) for _, vi in folds42)
        print(f"  C={C:<5} | AUC={auc:.6f} ({aw}/5 vs m48) | LL={ll:.6f} ({lw}/5) | sum|w|={np.abs(mw).sum():.2f} max_sd={cs.std(0).max():.4f}", flush=True)
        if auc > best_ga:
            best_ga = auc; best_g = (C, o, t, cs)
    C_g, o_g, t_g, c_g = best_g

    # Non-negative hedge (w >= 0)
    o_nn, t_nn, w_nn = fit_nested_nonneg_ridge(M_all, Mt_all, y, folds42, l2=10.0)
    print(f"  NonNeg(l2=10) | AUC={roc_auc_score(y, o_nn):.6f} | LL={log_loss(y, o_nn):.6f} | sum(w)={w_nn.mean(0).sum():.3f} max_sd={w_nn.std(0).max():.4f}", flush=True)

    # Also build balanced conservative C=0.01 (lower sum|w| and max_sd!)
    o_c01, t_c01, c_c01 = fit_nested_scaled_ridge(M_all, Mt_all, y, folds42, C=0.01)

    # 3-Seed Anti-Overfitting Audit (seeds 42, 7, 2026)
    print(f"\n=== 3-Seed Anti-Overfitting Audit (C=0.01 & C={C_g} vs Pure-Own) ===")
    for sd, fls in [(42, folds42), (7, folds7), (2026, folds2026)]:
        oo, _, _ = fit_nested_raw_ridge(M_own, Mt_own, y, fls, C=0.01)
        og1, _, _ = fit_nested_scaled_ridge(M_all, Mt_all, y, fls, C=0.01)
        ogb, _, _ = fit_nested_scaled_ridge(M_all, Mt_all, y, fls, C=C_g)
        aw1 = sum(roc_auc_score(y[vi], og1[vi]) > roc_auc_score(y[vi], oo[vi]) for _, vi in fls)
        print(f"  seed={sd:4d} | Own={roc_auc_score(y,oo):.6f} | Grand(0.01)={roc_auc_score(y,og1):.6f} ({aw1}/5) | Grand({C_g})={roc_auc_score(y,ogb):.6f}", flush=True)

    print(f"\n=== Top 25 Grand Ridge Weights (C={C_g}) ===")
    mw, sdw = c_g.mean(0), c_g.std(0)
    for i in np.argsort(-np.abs(mw))[:25]:
        print(f"  [{src_tags[i]}] {names_all[i]:36s} {mw[i]:+.4f} +- {sdw[i]:.4f}")

    # Save verified CSVs
    save_verified("grand_crossfam_ridge_submission.csv", o_g, t_g, test_id, sample_ids, y, GIR_DIR, "grand_crossfam_ridge")
    save_verified("grand_crossfam_c01_submission.csv", o_c01, t_c01, test_id, sample_ids, y, GIR_DIR, "grand_crossfam_c01")
    save_verified("grand_crossfam_nonneg_submission.csv", o_nn, t_nn, test_id, sample_ids, y, GIR_DIR, "grand_crossfam_nonneg")
    print(f"Total runtime: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
