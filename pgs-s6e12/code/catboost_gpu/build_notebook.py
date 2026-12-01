#!/usr/bin/env python3
"""
Builds model.ipynb for Kaggle GPU execution:
1. 100% Leak-Free 5-Fold Nested Sparse Spline-GAM (3 inner folds)
2. 5-Fold Residual CatBoost GPU (depth=4 and depth=5, baseline=Spline-GAM logit)
3. 5-Fold Standalone CatBoost GPU (depth=6)
"""

import json
from pathlib import Path


def make_code_cell(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


def make_md_cell(src: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": src.splitlines(keepends=True),
    }


def build_notebook():
    cells = [
        make_md_cell(
            "# PGS-S6E12: Nested Spline-GAM + CatBoost GPU Suite\n\n"
            "Runs on Kaggle GPU using the exact `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` split:\n"
            "1. **Stage 1:** 5-Fold Sparse Spline-GAM with 3-fold inner nested OOF margins.\n"
            "2. **Stage 2a:** Residual CatBoost GPU (`depth=4`, `l2_leaf_reg=15`).\n"
            "3. **Stage 2b:** Residual CatBoost GPU (`depth=5`, `l2_leaf_reg=20`).\n"
            "4. **Stage 2c:** Standalone CatBoost GPU (`depth=6`, `l2_leaf_reg=10`)."
        ),
        make_code_cell(
            "# Step 1: Imports & Path Discovery\n"
            "import gc\n"
            "import time\n"
            "import warnings\n"
            "from pathlib import Path\n\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "from catboost import CatBoostClassifier, Pool\n"
            "from scipy.special import logit, expit\n"
            "from sklearn.compose import ColumnTransformer\n"
            "from sklearn.linear_model import LogisticRegression\n"
            "from sklearn.metrics import roc_auc_score, average_precision_score, log_loss\n"
            "from sklearn.model_selection import StratifiedKFold\n"
            "from sklearn.pipeline import Pipeline\n"
            "from sklearn.preprocessing import OneHotEncoder, SplineTransformer\n\n"
            "warnings.filterwarnings('ignore')\n\n"
            "def resolve_paths():\n"
            "    for p in [\n"
            "        Path('/kaggle/input/playground-series-s6e12'),\n"
            "        Path('/kaggle/input/competitions/playground-series-s6e12'),\n"
            "    ]:\n"
            "        if (p / 'train.csv').exists():\n"
            "            w = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('.')\n"
            "            return p, w\n"
            "    root = Path('pgs-s6e12') if Path('pgs-s6e12/dataset/train.csv').exists() else Path('../..')\n"
            "    return root / 'dataset', root / 'oof_preds'\n\n"
            "DATA_DIR, OUT_DIR = resolve_paths()\n"
            "OUT_DIR.mkdir(parents=True, exist_ok=True)\n"
            "print('DATA_DIR:', DATA_DIR, '| OUT_DIR:', OUT_DIR)\n"
        ),
        make_code_cell(
            "# Step 2: Load Dataset\n"
            "train_df = pd.read_csv(DATA_DIR / 'train.csv')\n"
            "test_df = pd.read_csv(DATA_DIR / 'test.csv')\n"
            "sample_sub = pd.read_csv(DATA_DIR / 'sample_submission.csv')\n\n"
            "y = (train_df['attrition'] == 'Yes').astype(np.int32).values\n"
            "test_id = test_df['id'].values\n"
            "feat_cols = [c for c in test_df.columns if c != 'id']\n"
            "num_cols = [c for c in feat_cols if pd.api.types.is_numeric_dtype(train_df[c]) and not pd.api.types.is_bool_dtype(train_df[c])]\n"
            "cat_cols = [c for c in feat_cols if c not in num_cols]\n\n"
            "X = train_df[feat_cols].copy()\n"
            "X_test = test_df[feat_cols].copy()\n"
            "del train_df, test_df\n"
            "gc.collect()\n\n"
            "for c in num_cols:\n"
            "    X[c] = X[c].astype(np.float32)\n"
            "    X_test[c] = X_test[c].astype(np.float32)\n"
            "for c in cat_cols:\n"
            "    X[c] = X[c].astype(str)\n"
            "    X_test[c] = X_test[c].astype(str)\n\n"
            "skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)\n"
            "print(f'X: {X.shape}, X_test: {X_test.shape}, num={len(num_cols)}, cat={len(cat_cols)}')\n"
        ),
        make_code_cell(
            "# Step 3: Stage 1 — 100% Leak-Free Nested Sparse Spline-GAM\n"
            "def make_gam():\n"
            "    pre = ColumnTransformer([\n"
            "        ('spline', SplineTransformer(n_knots=8, degree=3, include_bias=False, sparse_output=True), num_cols),\n"
            "        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=True), cat_cols),\n"
            "    ], sparse_threshold=1.0)\n"
            "    return Pipeline([('pre', pre), ('clf', LogisticRegression(C=0.5, max_iter=100, solver='newton-cholesky'))])\n\n"
            "oof_gam = np.zeros(len(X), dtype=np.float64)\n"
            "test_gam = np.zeros(len(X_test), dtype=np.float64)\n"
            "init_folds = {}\n\n"
            "for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):\n"
            "    t0 = time.time()\n"
            "    X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]\n"
            "    X_va, y_va = X.iloc[va_idx], y[va_idx]\n"
            "    inner_skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=100 + fold)\n"
            "    inner_oof = np.zeros(len(tr_idx), dtype=np.float64)\n"
            "    for in_tr, in_va in inner_skf.split(X_tr, y_tr):\n"
            "        p_in = make_gam()\n"
            "        p_in.fit(X_tr.iloc[in_tr], y_tr[in_tr])\n"
            "        inner_oof[in_va] = p_in.predict_proba(X_tr.iloc[in_va])[:, 1]\n"
            "        del p_in\n"
            "    p_out = make_gam()\n"
            "    p_out.fit(X_tr, y_tr)\n"
            "    va_p = p_out.predict_proba(X_va)[:, 1]\n"
            "    te_p = p_out.predict_proba(X_test)[:, 1]\n"
            "    oof_gam[va_idx] = va_p\n"
            "    test_gam += te_p / 5.0\n"
            "    init_folds[fold] = (\n"
            "        logit(np.clip(inner_oof, 1e-5, 1 - 1e-5)).astype(np.float32),\n"
            "        logit(np.clip(va_p, 1e-5, 1 - 1e-5)).astype(np.float32),\n"
            "        logit(np.clip(te_p, 1e-5, 1 - 1e-5)).astype(np.float32),\n"
            "    )\n"
            "    del p_out\n"
            "    gc.collect()\n"
            "    print(f'[Spline-GAM Fold {fold}] AUC={roc_auc_score(y_va, va_p):.6f} ({time.time()-t0:.1f}s)')\n\n"
            "print(f'>>> Spline-GAM 5-Fold AUC={roc_auc_score(y, oof_gam):.6f}')\n"
        ),
        make_code_cell(
            "# Step 4: CatBoost GPU Models (Residual depth=4, Residual depth=5, Standalone depth=6)\n"
            "def run_catboost_5fold(depth, l2, lr, use_baseline, seed_offset, tag):\n"
            "    t0 = time.time()\n"
            "    oof = np.zeros(len(X), dtype=np.float64)\n"
            "    test_p = np.zeros(len(X_test), dtype=np.float64)\n"
            "    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):\n"
            "        if use_baseline:\n"
            "            b_tr, b_va, b_te = init_folds[fold]\n"
            "            tr_pool = Pool(X.iloc[tr_idx], y[tr_idx], cat_features=cat_cols, baseline=b_tr)\n"
            "            va_pool = Pool(X.iloc[va_idx], y[va_idx], cat_features=cat_cols, baseline=b_va)\n"
            "            te_pool = Pool(X_test, cat_features=cat_cols, baseline=b_te)\n"
            "        else:\n"
            "            tr_pool = Pool(X.iloc[tr_idx], y[tr_idx], cat_features=cat_cols)\n"
            "            va_pool = Pool(X.iloc[va_idx], y[va_idx], cat_features=cat_cols)\n"
            "            te_pool = Pool(X_test, cat_features=cat_cols)\n"
            "        model = CatBoostClassifier(\n"
            "            iterations=6000,\n"
            "            learning_rate=lr,\n"
            "            depth=depth,\n"
            "            l2_leaf_reg=l2,\n"
            "            loss_function='Logloss',\n"
            "            eval_metric='AUC',\n"
            "            task_type='GPU',\n"
            "            random_seed=42 + seed_offset + fold,\n"
            "            early_stopping_rounds=200,\n"
            "            verbose=False,\n"
            "        )\n"
            "        model.fit(tr_pool, eval_set=va_pool, use_best_model=True)\n"
            "        va_p = model.predict_proba(va_pool)[:, 1]\n"
            "        te_p = model.predict_proba(te_pool)[:, 1]\n"
            "        oof[va_idx] = va_p\n"
            "        test_p += te_p / 5.0\n"
            "        print(f'  [{tag} Fold {fold}] AUC={roc_auc_score(y[va_idx], va_p):.6f} | iter={model.get_best_iteration()}')\n"
            "        del tr_pool, va_pool, te_pool, model\n"
            "        gc.collect()\n"
            "    auc = roc_auc_score(y, oof)\n"
            "    ll = log_loss(y, oof)\n"
            "    print(f'>>> [{tag}] 5-Fold AUC={auc:.6f} | PR={average_precision_score(y, oof):.6f} | LogLoss={ll:.6f} ({time.time()-t0:.1f}s)')\n"
            "    np.save(OUT_DIR / f'oof_{tag}.npy', oof.astype(np.float32))\n"
            "    np.save(OUT_DIR / f'test_{tag}.npy', test_p.astype(np.float32))\n"
            "    return oof, test_p\n\n"
            "oof_cb4, test_cb4 = run_catboost_5fold(depth=4, l2=15.0, lr=0.05, use_baseline=True, seed_offset=0, tag='res_cb4')\n"
            "oof_cb5, test_cb5 = run_catboost_5fold(depth=5, l2=20.0, lr=0.04, use_baseline=True, seed_offset=100, tag='res_cb5')\n"
            "oof_cb6, test_cb6 = run_catboost_5fold(depth=6, l2=10.0, lr=0.05, use_baseline=False, seed_offset=200, tag='std_cb6')\n"
        ),
        make_code_cell(
            "# Step 5: CatBoost Suite Blend & Submission Export\n"
            "blend_oof = expit((\n"
            "    logit(np.clip(oof_cb4, 1e-6, 1 - 1e-6)) +\n"
            "    logit(np.clip(oof_cb5, 1e-6, 1 - 1e-6)) +\n"
            "    logit(np.clip(oof_cb6, 1e-6, 1 - 1e-6))\n"
            ") / 3.0)\n"
            "blend_test = expit((\n"
            "    logit(np.clip(test_cb4, 1e-6, 1 - 1e-6)) +\n"
            "    logit(np.clip(test_cb5, 1e-6, 1 - 1e-6)) +\n"
            "    logit(np.clip(test_cb6, 1e-6, 1 - 1e-6))\n"
            ") / 3.0)\n"
            "print(f'>>> CatBoost 3-Model Equal Logit Blend OOF AUC={roc_auc_score(y, blend_oof):.6f} | LogLoss={log_loss(y, blend_oof):.6f}')\n\n"
            "sub = pd.DataFrame({'id': test_id, 'attrition': np.clip(blend_test, 1e-6, 1 - 1e-6)})\n"
            "assert len(sub) == len(sample_sub) and (sub['id'].values == sample_sub['id'].values).all()\n"
            "sub.to_csv(OUT_DIR / 'submission.csv', index=False)\n"
            "sub.to_csv(OUT_DIR / 'catboost_gpu_suite_submission.csv', index=False)\n"
            "print('Saved submission.csv and CatBoost OOF/test arrays to', OUT_DIR)\n"
        ),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "cells": cells,
    }
    out_path = Path(__file__).resolve().parent / "model.ipynb"
    out_path.write_text(json.dumps(nb, indent=1))
    print(f"Generated {out_path} ({len(cells)} cells)")


if __name__ == "__main__":
    build_notebook()
