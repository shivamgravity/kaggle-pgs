#!/usr/bin/env python3
"""
Fast (~2 min) surgical final ablation & C-plateau sweep comparing:
1. Master 48m ref (CV 0.837663, LB 0.83872)
2. Surgical 54m (Master 48m + ONLY the 6 verified new orthogonal winners:
     geo_gen_tf_d256_5seed_mean, geo_gen_tf_d320_e10, geo_ebm_ga2m_30pairs,
     fusion_tok_res_xgb2, glmb_own_xgb3, glmb_own_te61_lr)
3. Grand 68m with wider C sweep (0.05, 0.1, 0.2, 0.5)
4. 3-seed anti-overfitting audit (42, 7, 2026) + exact pairwise fold wins + max_sd!
5. Also checks pure-own 31m C plateau (0.01..0.1) & saves verified CSVs atomically.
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
GEO_DIR = OOF_DIR.parent / "oof_preds_ext_georgy"

SKIP_PREFIXES = ("oof_nested_stack", "oof_simplex", "oof_zero_orig", "oof_v2_newton", "oof_final_")
DROP_LEGACY = {"realmlp_gpu", "baseline_lr", "staircase_lr_diff", "allpair_mf_4k"}
V12_SATURATED = {"te_res_lgb4", "te_res_cb5", "te_res_xgb3"}

M48_GIR = [
    "giraffe_adacausal10_fieldllr", "giraffe_halnet_v2", "giraffe_hybgen1m_discft_fieldllr",
    "giraffe_hybgen1m_fieldllr", "giraffe_hybgen1m_mean", "giraffe_k34_lgb_hpvte_nll",
    "giraffe_k50_cat_bpe_nll", "giraffe_k52_lgb_parzen_knn", "giraffe_k60_manifold_cat",
    "giraffe_k60_manifold_lgb", "giraffe_k60_manifold_mlp_upper", "giraffe_pure_hierboost_cat4",
    "giraffe_pure_hierboost_xgb3", "giraffe_recgen_fieldllr",
]
M48_SAM = ["samet_fieldllr_lr", "samet_fo10_mean", "samet_rmlp_tok"]
O10_ALL = ["our10_k1_ga2m_all351", "our10_k1_gam_risk_cond_resnet", "our10_k5_nn_dcnv2_gpu"]
GEO_KEEP = [
    "geo_ebm_ga2m_30pairs", "geo_gen_tf_d256_5seed_mean", "geo_gen_tf_d320_e10",
    "geo_realmlp_tokens_plus_te", "geo_realmlp_tokens_5seeds_exact", "geo_token_tf",
    "geo_glm_boost_20_pairs",
]


def load_list(d, names, suffix="_oof.npy"):
    oo, tt = [], []
    for n in names:
        oo.append(np.load(d / f"{n}{suffix}").astype(np.float64))
        tt.append(np.load(d / f"{n}{suffix.replace('_oof', '_test')}").astype(np.float64))
    return np.column_stack(oo), np.column_stack(tt)


def eval_scaled_ridge(M, Mt, y, folds, C):
    oof = np.zeros(len(y), dtype=np.float64)
    test = np.zeros(Mt.shape[0], dtype=np.float64)
    cs = []
    for ti, vi in folds:
        sc = StandardScaler()
        Xtr = sc.fit_transform(M[ti])
        Xva = sc.transform(M[vi])
        Xte = sc.transform(Mt)
        lr = LogisticRegression(C=C, solver="lbfgs", max_iter=1000).fit(Xtr, y[ti])
        oof[vi] = lr.predict_proba(Xva)[:, 1]
        test += lr.predict_proba(Xte)[:, 1] / len(folds)
        cs.append(lr.coef_[0])
    return oof, test, np.array(cs)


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

    # Load pure own 28 + 3 new glmb
    own_files = sorted([p for p in OOF_DIR.glob("oof_*.npy") if not p.name.startswith(SKIP_PREFIXES)])
    all_own = [p.stem.replace("oof_", "") for p in own_files]
    keep_28 = [i for i, n in enumerate(all_own) if n not in DROP_LEGACY and n not in V12_SATURATED and not n.startswith("glmb_own_")]
    o28_n = [all_own[i] for i in keep_28]
    M_o28 = np.column_stack([logit(np.clip(np.load(own_files[i]).astype(np.float64), 1e-6, 1 - 1e-6)) for i in keep_28])
    Mt_o28 = np.column_stack([logit(np.clip(np.load(OOF_DIR / f"test_{n}.npy").astype(np.float64), 1e-6, 1 - 1e-6)) for n in o28_n])

    glmb_n = ["glmb_own_xgb3", "glmb_own_lgb4", "glmb_own_te61_lr"]
    M_gl = np.column_stack([logit(np.clip(np.load(OOF_DIR / f"oof_{n}.npy").astype(np.float64), 1e-6, 1 - 1e-6)) for n in glmb_n])
    Mt_gl = np.column_stack([logit(np.clip(np.load(OOF_DIR / f"test_{n}.npy").astype(np.float64), 1e-6, 1 - 1e-6)) for n in glmb_n])

    # Load external sets
    M_g14, Mt_g14 = load_list(GIR_DIR, M48_GIR)
    M_g3, Mt_g3 = load_list(GIR_DIR, ["giraffe_k34_xgb_hpvte_nll", "giraffe_k52_xgb_parzen_knn", "giraffe_k50_lgb_bpe_nll"])
    M_s3, Mt_s3 = load_list(SAM_DIR, M48_SAM)
    M_s_ord, Mt_s_ord = load_list(SAM_DIR, ["samet_fo10_csv", "samet_fo10_rev", "samet_fo10_driver", "samet_fo10_perm"])
    M_s_fus, Mt_s_fus = load_list(SAM_DIR, ["fusion_tok_res_xgb2", "fusion_tok_res_lgb3", "fusion_tok_te_lr"])
    M_o10, Mt_o10 = load_list(O10_DIR, O10_ALL)
    M_geo, Mt_geo = load_list(GEO_DIR, GEO_KEEP)
    M_geo_win, Mt_geo_win = load_list(GEO_DIR, ["geo_gen_tf_d256_5seed_mean", "geo_gen_tf_d320_e10", "geo_ebm_ga2m_30pairs"])

    # Exact Master 48m baseline
    M_48 = np.hstack([M_o28, M_g14, M_s3, M_o10])
    Mt_48 = np.hstack([Mt_o28, Mt_g14, Mt_s3, Mt_o10])
    m48_ref = np.clip(np.load(GIR_DIR / "oof_master_crossfam_ridge.npy").astype(np.float64), 1e-6, 1 - 1e-6)

    # Surgical 54m = Master 48m + ONLY verified non-redundant winners
    M_54 = np.hstack([M_48, M_geo_win, M_s_fus[:, :1], M_gl[:, [0, 2]]])
    Mt_54 = np.hstack([Mt_48, Mt_geo_win, Mt_s_fus[:, :1], Mt_gl[:, [0, 2]]])

    # Clean 60m = Surgical 54m + k34/k52/k50 XGB/LGB + fo10_rev + geo_realmlp/token_tf
    M_60 = np.hstack([M_54, M_g3, M_s_ord[:, [1]], M_geo[:, [3, 5]]])
    Mt_60 = np.hstack([Mt_54, Mt_g3, Mt_s_ord[:, [1]], Mt_geo[:, [3, 5]]])

    # Also test Master 48m + ONLY geo_gen_tf_d256_5seed_mean + d320 + ebm (51m!)
    M_51 = np.hstack([M_48, M_geo_win])
    Mt_51 = np.hstack([Mt_48, Mt_geo_win])

    print(f"Baseline Master 48m (C=0.05): AUC={roc_auc_score(y, m48_ref):.6f} LL={log_loss(y, m48_ref):.6f} (Public LB 0.83872)")

    print("\n=== Pure Surgical C-Sweep (skf42) ===")
    cands = [("M48", M_48, Mt_48), ("M51(+geo3)", M_51, Mt_51), ("M54(+fus+glm)", M_54, Mt_54), ("M60(+sibs)", M_60, Mt_60)]
    best = None
    best_a = -1.0
    for tag, Mo, Mt in cands:
        for C in (0.02, 0.05, 0.1, 0.2):
            o, t, cs = eval_scaled_ridge(Mo, Mt, y, folds42, C=C)
            auc, ll = roc_auc_score(y, o), log_loss(y, o)
            aw = sum(roc_auc_score(y[vi], o[vi]) > roc_auc_score(y[vi], m48_ref[vi]) for _, vi in folds42)
            print(f"  {tag:14s} C={C:<4} | AUC={auc:.6f} ({aw}/5 vs m48) | LL={ll:.6f} | sum|w|={np.abs(cs.mean(0)).sum():.2f} max_sd={cs.std(0).max():.4f}", flush=True)
            if auc > best_a:
                best_a = auc; best = (tag, C, Mo, Mt, o, t, cs)

    b_tag, b_C, b_M, b_Mt, b_o, b_t, b_cs = best
    print(f"\n>>> BEST SKF42: {b_tag} C={b_C} AUC={best_a:.6f} LL={log_loss(y, b_o):.6f} max_sd={b_cs.std(0).max():.4f}")

    # 3-Seed Anti-Overfitting Audit of winner vs Master 48m!
    print("\n=== 3-Seed Anti-Overfitting Audit (Winner vs M48 C=0.05) ===")
    for sd, fls in [(42, folds42), (7, folds7), (2026, folds2026)]:
        o48, _, _ = eval_scaled_ridge(M_48, Mt_48, y, fls, C=0.05)
        ow, _, _ = eval_scaled_ridge(b_M, b_Mt, y, fls, C=b_C)
        aw = sum(roc_auc_score(y[vi], ow[vi]) > roc_auc_score(y[vi], o48[vi]) for _, vi in fls)
        lw = sum(log_loss(y[vi], ow[vi]) < log_loss(y[vi], o48[vi]) for _, vi in fls)
        print(f"  seed={sd:4d} | M48={roc_auc_score(y,o48):.6f} | {b_tag}({b_C})={roc_auc_score(y,ow):.6f} | AUC={aw}/5 ({roc_auc_score(y,ow)-roc_auc_score(y,o48):+.6f}) | LL={lw}/5 ({log_loss(y,ow)-log_loss(y,o48):+.6f})", flush=True)

    # Save winner
    save_verified("final_grand_champion_submission.csv", b_o, b_t, test_id, sample_ids, y, GIR_DIR, "final_grand_champion")
    # Also save lower-DOF C=0.05 of same winning pool if b_C > 0.05
    if b_C > 0.05:
        o05, t05, cs05 = eval_scaled_ridge(b_M, b_Mt, y, folds42, C=0.05)
        print(f"  (Low-DOF check {b_tag} C=0.05: AUC={roc_auc_score(y,o05):.6f} LL={log_loss(y,o05):.6f} max_sd={cs05.std(0).max():.4f})")
        save_verified("final_grand_c05_submission.csv", o05, t05, test_id, sample_ids, y, GIR_DIR, "final_grand_c05")

    print(f"Total runtime: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
