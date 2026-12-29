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
        "stair_res_lgb3",
        "stair_res_xgb2",
        "orig_te_lgb3",
        "staircase_lr_c01",
        "staircase_lr_c08",
        "res_lgb4",
        "res_xgb3",
        "res_xgb2",
        "std_lgb7",
        "std_cb6",
        "res_cb4",
        "res_cb5",
        "tabm_gpu",
        "realmlp_gpu",
        "baseline_lgb",
        "spline_gam",
        "baseline_lr",
    ]

    stair_models = {
        "stair_res_lgb3",
        "stair_res_xgb2",
        "orig_te_lgb3",
        "staircase_lr_c01",
        "staircase_lr_c08",
    }

    v2_models = {
        "res_lgb4",
        "res_xgb3",
        "res_xgb2",
        "std_lgb7",
        "std_cb6",
        "res_cb4",
        "res_cb5",
        "tabm_gpu",
        "realmlp_gpu",
        "baseline_lgb",
        "spline_gam",
        "baseline_lr",
    }

    v1_models = {
        "res_lgb4",
        "res_xgb3",
        "res_xgb2",
        "std_lgb7",
        "baseline_lgb",
        "spline_gam",
        "baseline_lr",
    }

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
            o = np.load(oof_p).astype(np.float64)
            t = np.load(test_p).astype(np.float64)
            assert o.shape[0] == len(y), f"{name} oof length mismatch: {o.shape[0]} vs {len(y)}"
            assert t.shape[0] == len(test_df), f"{name} test length mismatch: {t.shape[0]} vs {len(test_df)}"
            assert np.isfinite(o).all() and np.isfinite(t).all(), f"{name} has NaN/Inf"
            auc = roc_auc_score(y, o)
            pr = average_precision_score(y, o)
            ll = log_loss(y, o)
            lo = logit(np.clip(o, 1e-6, 1 - 1e-6))
            print(f"  {name:16s} | OOF AUC={auc:.6f} | PR-AUC={pr:.6f} | LogLoss={ll:.6f} | logit={lo.mean():+.3f}±{lo.std():.3f}")
            models.append(name)
            oofs.append(o)
            tests.append(t)

    X_oof = np.column_stack([logit(np.clip(o, 1e-6, 1 - 1e-6)) for o in oofs])
    X_test = np.column_stack([logit(np.clip(t, 1e-6, 1 - 1e-6)) for t in tests])

    # Diversity check against best single model (res_xgb2)
    if "res_xgb2" in models:
        ref_i = models.index("res_xgb2")
        print("\nLogit correlation vs res_xgb2:")
        for i, m in enumerate(models):
            corr = np.corrcoef(X_oof[:, ref_i], X_oof[:, i])[0, 1]
            print(f"  {m:16s} : r = {corr:.5f}")

    # Check per-fold alignment (quick sanity check: each model's AUC on fold 0..4)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    def eval_ridge_subset(label, col_idx, c_vals=(0.005, 0.01, 0.05, 0.2, 1.0)):
        print(f"\n--- Subset: {label} ({len(col_idx)} models) ---")
        sub_models = [models[i] for i in col_idx]
        Xo = X_oof[:, col_idx]
        Xt = X_test[:, col_idx]
        best = (-1.0, None, None, None, None)
        for c_val in c_vals:
            nested_oof = np.zeros(len(y), dtype=np.float64)
            nested_test = np.zeros(len(test_df), dtype=np.float64)
            coefs = []
            for tr_idx, va_idx in skf.split(Xo, y):
                meta = LogisticRegression(C=c_val, max_iter=500, solver="lbfgs")
                meta.fit(Xo[tr_idx], y[tr_idx])
                nested_oof[va_idx] = meta.predict_proba(Xo[va_idx])[:, 1]
                nested_test += meta.predict_proba(Xt)[:, 1] / skf.n_splits
                coefs.append(meta.coef_[0])

            auc = roc_auc_score(y, nested_oof)
            ll = log_loss(y, nested_oof)
            mean_coef = np.mean(coefs, axis=0)
            max_csd = float(np.max(np.std(coefs, axis=0)))
            print(f"  [Ridge C={c_val:<5}] OOF AUC={auc:.6f} | LogLoss={ll:.6f} | max_c_std={max_csd:.4f} | Coefs={ {k: round(float(v), 4) for k, v in zip(sub_models, mean_coef)} }", flush=True)
            if auc > best[0]:
                best = (auc, ll, f"{label}_ridge_C{c_val}", nested_oof, nested_test)
        return best

    def eval_simplex_subset(label, col_idx):
        sub_models = [models[i] for i in col_idx]
        Xo = X_oof[:, col_idx]
        Xt = X_test[:, col_idx]
        simplex_oof = np.zeros(len(y), dtype=np.float64)
        simplex_test = np.zeros(len(test_df), dtype=np.float64)
        s_weights = []
        for tr_idx, va_idx in skf.split(Xo, y):
            Xtr = Xo[tr_idx]
            ytr = y[tr_idx]
            n_m = Xtr.shape[1]
            inv_n = 1.0 / len(ytr)

            def loss_and_grad(w):
                z = Xtr @ w
                loss = np.mean(np.logaddexp(0.0, z) - ytr * z)
                p = expit(z)
                grad = (Xtr.T @ (p - ytr)) * inv_n
                return loss, grad

            res = minimize(
                loss_and_grad,
                np.ones(n_m) / n_m,
                jac=True,
                method="SLSQP",
                bounds=[(0.0, 1.0)] * n_m,
                constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(n_m)},
                options={"maxiter": 200, "ftol": 1e-10},
            )
            w = np.maximum(res.x, 0.0)
            w /= w.sum()
            s_weights.append(w)
            simplex_oof[va_idx] = expit(Xo[va_idx] @ w)
            simplex_test += expit(Xt @ w) / skf.n_splits

        s_auc = roc_auc_score(y, simplex_oof)
        s_ll = log_loss(y, simplex_oof)
        mean_sw = np.mean(s_weights, axis=0)
        max_sd = float(np.max(np.std(s_weights, axis=0)))
        print(f"  [Simplex LL    ] OOF AUC={s_auc:.6f} | LogLoss={s_ll:.6f} | max_w_std={max_sd:.4f} | Weights={ {k: round(float(v), 4) for k, v in zip(sub_models, mean_sw) if v >= 0.001} }", flush=True)
        return (s_auc, s_ll, f"{label}_simplex_ll", simplex_oof, simplex_test)

    # 1. Equal Logit Average of top 4 GBDTs (res_lgb4, res_xgb3, res_xgb2, std_lgb7)
    top_idx = [i for i, m in enumerate(models) if m in {"res_lgb4", "res_xgb3", "res_xgb2", "std_lgb7"}]
    if top_idx:
        eq_oof = expit(X_oof[:, top_idx].mean(axis=1))
        print(f"\n[Equal Logit Blend ({'+'.join(models[i] for i in top_idx)})] OOF AUC={roc_auc_score(y, eq_oof):.6f} | LogLoss={log_loss(y, eq_oof):.6f}")

    # 2. Subset ablations
    idx_v2 = [i for i, m in enumerate(models) if m in v2_models]
    idx_stair_only = [i for i, m in enumerate(models) if m in stair_models]
    idx_clean_core = [i for i, m in enumerate(models) if m in (stair_models | {"res_xgb2", "res_lgb4", "std_cb6", "tabm_gpu", "std_lgb7"})]
    idx_all = list(range(len(models)))

    best_candidates = []
    if idx_v2:
        v2_r = eval_ridge_subset("v2_12m", idx_v2, c_vals=(0.01, 0.05, 0.2))
        v2_s = eval_simplex_subset("v2_12m", idx_v2)
        best_candidates.extend([v2_r, v2_s])

    if idx_stair_only:
        st_r = eval_ridge_subset("stair_only", idx_stair_only, c_vals=(0.005, 0.01, 0.05, 0.2))
        st_s = eval_simplex_subset("stair_only", idx_stair_only)
        best_candidates.extend([st_r, st_s])

    if len(idx_clean_core) > len(idx_stair_only) and idx_stair_only:
        cc_r = eval_ridge_subset("clean_core", idx_clean_core, c_vals=(0.005, 0.01, 0.05, 0.2))
        cc_s = eval_simplex_subset("clean_core", idx_clean_core)
        best_candidates.extend([cc_r, cc_s])

    if len(idx_all) > len(idx_v2):
        all_r = eval_ridge_subset(f"all_{len(idx_all)}m", idx_all, c_vals=(0.005, 0.01, 0.05, 0.2))
        all_s = eval_simplex_subset(f"all_{len(idx_all)}m", idx_all)
        best_candidates.extend([all_r, all_s])

    # Paired fold-by-fold stability vs v2 reference (if present)
    v2_ref_p = OOF_DIR / "oof_nested_stack_v2.npy"
    v2_ref = np.load(v2_ref_p).astype(np.float64) if v2_ref_p.exists() else None
    if v2_ref is not None:
        print("\nPaired 5-fold AUC deltas vs Stack v2 (0.836499):")
        for auc, ll, name, oof_c, _ in best_candidates:
            wins = 0
            deltas = []
            for _, va_idx in skf.split(X_oof, y):
                d = roc_auc_score(y[va_idx], oof_c[va_idx]) - roc_auc_score(y[va_idx], v2_ref[va_idx])
                deltas.append(d)
                if d > 0:
                    wins += 1
            print(f"  {name:28s} | OOF={auc:.6f} | LL={ll:.6f} | meanΔ={np.mean(deltas):+.6f}±{np.std(deltas):.6f} | wins={wins}/5")

    best_auc, best_ll, best_name, best_oof, best_test = max(best_candidates, key=lambda x: x[0])

    # Always preserve v1 (0.83760 LB) and v2 (0.83766 LB)
    tag = "v3" if idx_stair_only else "v2"
    np.save(OOF_DIR / f"oof_nested_stack_{tag}.npy", best_oof)
    np.save(OOF_DIR / f"test_nested_stack_{tag}.npy", best_test)

    # Also save the best constrained non-negative Simplex candidate separately for safe final selection!
    simplex_cands = [c for c in best_candidates if c[2].endswith("_simplex_ll")]
    if simplex_cands:
        sa, sl, sn, so, st = max(simplex_cands, key=lambda x: x[0])
        np.save(OOF_DIR / f"oof_nested_simplex_{tag}.npy", so)
        np.save(OOF_DIR / f"test_nested_simplex_{tag}.npy", st)
        simp_sub = pd.DataFrame({"id": test_df["id"].values, "attrition": np.clip(st, 1e-6, 1.0 - 1e-6)})
        simp_path = SUB_DIR / f"nested_simplex_{tag}_submission.csv"
        simp_sub.to_csv(simp_path, index=False)
        print(f"\nSaved constrained Simplex ({sn}): OOF AUC={sa:.6f} | LogLoss={sl:.6f} -> {simp_path}")

    sub = pd.DataFrame({"id": test_df["id"].values, "attrition": np.clip(best_test, 1e-6, 1.0 - 1e-6)})
    assert len(sub) == len(sample_sub)
    assert (sub["id"].values == sample_sub["id"].values).all()
    assert not sub["attrition"].isna().any()

    out_path = SUB_DIR / f"nested_spline_residual_stack_{tag}_submission.csv"
    sub.to_csv(out_path, index=False)
    print(f"Selected best nested stack ({best_name}): OOF AUC={best_auc:.6f} | LogLoss={best_ll:.6f}")
    print(f"Saved verified submission: {out_path} ({len(sub):,} rows, mean pred={sub['attrition'].mean():.6f})")


if __name__ == "__main__":
    main()
