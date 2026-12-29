#!/usr/bin/env python3
"""
Builds the upgraded, leak-free, properly calibrated RealMLP-TD Kaggle GPU notebook:
- Fixes the Dec 1 miscalibration (explicitly passes use_ls=False; verifies logit mean/std & LL).
- Adds exact-value discrete tokens (dec1/floor/MI-chunks) + vectorized inner-10F
  heavily smoothed TE (sm=80 for monthly_income, sm=40 for 11 discrete numerics)
  + strictly inductive per-fold mi_log_freq.
- Exact StratifiedKFold(n_splits=5, shuffle=True, random_state=42).
- Uses batch_size=1024 for ~10-14 min total 5-fold runtime on T4 GPU (safe inside ~43m quota).
"""

import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent


def make_code(src: str):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}


def make_md(src: str):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def build():
    cells = [
        make_md(
            "# PGS-S6E12 — Exact-Token RealMLP-TD GPU (Calibrated, Leak-Free 5-Fold)\n\n"
            "Fixes the Dec 1 `RealMLP-TD` label-smoothing miscalibration (`LL=0.3641`, logit `-1.597±1.006`) "
            "via `use_ls=False` and equips it with our verified breakthrough features:\n"
            "- Raw 27 features + 1-decimal digits + floor tokens + `monthly_income` digit chunks\n"
            "- Fast vectorized **inner-10-fold heavily smoothed TE** (`sm=80` on `monthly_income`, `sm=40` otherwise)\n"
            "- Strictly inductive per-fold `mi_log_freq` (zero test coupling)\n"
            "- Exact `StratifiedKFold(5, shuffle=True, random_state=42)`"
        ),
        make_code(
            "import subprocess, sys\n"
            "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'pytabkit'])\n"
            "print('PyTabKit ready.', flush=True)\n"
        ),
        make_code(
            "import gc, time, warnings\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import torch\n"
            "from scipy.special import logit\n"
            "from sklearn.metrics import roc_auc_score, average_precision_score, log_loss\n"
            "from sklearn.model_selection import StratifiedKFold\n"
            "from pytabkit import RealMLP_TD_Classifier\n"
            "warnings.filterwarnings('ignore')\n"
            "print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), flush=True)\n"
            "if torch.cuda.is_available():\n"
            "    print('GPU:', torch.cuda.get_device_name(0), flush=True)\n\n"
            "def find_data():\n"
            "    for p in [Path('/kaggle/input/playground-series-s6e12'), Path('/kaggle/input/competitions/playground-series-s6e12')]:\n"
            "        if (p / 'train.csv').exists():\n"
            "            return p\n"
            "    raise FileNotFoundError('Dataset not found')\n\n"
            "DATA_DIR = find_data()\n"
            "OUT_DIR = Path('/kaggle/working')\n"
            "OUT_DIR.mkdir(parents=True, exist_ok=True)\n\n"
            "train_df = pd.read_csv(DATA_DIR / 'train.csv')\n"
            "test_df = pd.read_csv(DATA_DIR / 'test.csv')\n"
            "y = (train_df['attrition'] == 'Yes').astype(np.int64).values\n"
            "test_id = test_df['id'].values\n"
            "raw_cols = [c for c in test_df.columns if c != 'id']\n\n"
            "BASE_CATS = ['gender', 'marital_status', 'education_level', 'department', 'job_role', 'work_mode', 'uses_ai_tools_at_work']\n"
            "FLOAT_COLS = [\n"
            "    'salary_hike_pct', 'years_at_company', 'total_working_years', 'years_since_promotion',\n"
            "    'overtime_hours_per_week', 'manager_support_score', 'burnout_score', 'engagement_score',\n"
            "    'work_life_balance_score', 'last_review_score', 'perceived_ai_job_risk'\n"
            "]\n"
            "TE_COLS = [\n"
            "    'monthly_income', 'burnout_score', 'engagement_score', 'work_life_balance_score',\n"
            "    'manager_support_score', 'overtime_hours_per_week', 'salary_hike_pct',\n"
            "    'commute_minutes', 'years_at_company', 'total_working_years',\n"
            "    'years_since_promotion', 'age'\n"
            "]\n\n"
            "def add_base_feats(df):\n"
            "    out = df[raw_cols].copy()\n"
            "    for c in FLOAT_COLS:\n"
            "        v = out[c].values.astype(np.float32)\n"
            "        out[f'{c}_dec1'] = (np.round(v * 10.0).astype(np.int32) % 10).astype(np.float32)\n"
            "        out[f'{c}_floor'] = np.floor(v).astype(np.float32)\n"
            "    mi = out['monthly_income'].values.astype(np.int32)\n"
            "    out['mi_k'] = (mi // 1000).astype(np.float32)\n"
            "    out['mi_d3'] = ((mi // 100) % 10).astype(np.float32)\n"
            "    out['mi_d2'] = ((mi // 10) % 10).astype(np.float32)\n"
            "    out['mi_d1'] = (mi % 10).astype(np.float32)\n"
            "    return out\n\n"
            "X_base = add_base_feats(train_df)\n"
            "X_te_base = add_base_feats(test_df)\n"
            "for c in X_base.columns:\n"
            "    if c not in BASE_CATS:\n"
            "        X_base[c] = X_base[c].astype(np.float32)\n"
            "        X_te_base[c] = X_te_base[c].astype(np.float32)\n"
            "# Add low/medium-card discrete score tokens as categorical embeddings for neural cliff capture!\n"
            "EMB_TOKS = ['burnout_score', 'engagement_score', 'work_life_balance_score', 'manager_support_score', 'commute_minutes', 'age']\n"
            "all_cats = list(BASE_CATS)\n"
            "for c in BASE_CATS:\n"
            "    cats = sorted(X_base[c].astype(str).unique())\n"
            "    X_base[c] = pd.Categorical(X_base[c].astype(str), categories=cats)\n"
            "    X_te_base[c] = pd.Categorical(X_te_base[c].astype(str), categories=cats)\n"
            "for c in EMB_TOKS:\n"
            "    cn = f'{c}_cat'\n"
            "    cats = sorted(pd.concat([X_base[c], X_te_base[c]]).astype(str).unique())\n"
            "    X_base[cn] = pd.Categorical(X_base[c].astype(str), categories=cats)\n"
            "    X_te_base[cn] = pd.Categorical(X_te_base[c].astype(str), categories=cats)\n"
            "    all_cats.append(cn)\n"
            "del train_df, test_df\n"
            "gc.collect()\n"
            "print(f'X_base: {X_base.shape} | num_cats={len(all_cats)}', flush=True)\n"
        ),
        make_code(
            "def compute_inner_10fold_te(tr_keys, tr_y, va_keys, te_keys, smoothing, inner_splits):\n"
            "    prior = float(tr_y.mean())\n"
            "    tr_enc = np.full(len(tr_y), prior, dtype=np.float32)\n"
            "    s_tr = pd.Series(tr_keys)\n"
            "    uniq = s_tr.value_counts().index\n"
            "    idx_map = {k: i for i, k in enumerate(uniq)}\n"
            "    n_k = len(uniq)\n"
            "    tr_codes = s_tr.map(idx_map).values.astype(np.int32)\n"
            "    va_codes = pd.Series(va_keys).map(idx_map).fillna(-1).values.astype(np.int32)\n"
            "    te_codes = pd.Series(te_keys).map(idx_map).fillna(-1).values.astype(np.int32)\n"
            "    tot_cnt = np.bincount(tr_codes, minlength=n_k).astype(np.float64)\n"
            "    tot_sum = np.bincount(tr_codes, weights=tr_y, minlength=n_k).astype(np.float64)\n"
            "    for _, iva in inner_splits:\n"
            "        c_va = np.bincount(tr_codes[iva], minlength=n_k).astype(np.float64)\n"
            "        s_va = np.bincount(tr_codes[iva], weights=tr_y[iva], minlength=n_k).astype(np.float64)\n"
            "        rates = (tot_sum - s_va + smoothing * prior) / (tot_cnt - c_va + smoothing)\n"
            "        tr_enc[iva] = rates[tr_codes[iva]].astype(np.float32)\n"
            "    full_rates = (tot_sum + smoothing * prior) / (tot_cnt + smoothing)\n"
            "    va_enc = np.where(va_codes >= 0, full_rates[np.maximum(va_codes, 0)], prior).astype(np.float32)\n"
            "    te_enc = np.where(te_codes >= 0, full_rates[np.maximum(te_codes, 0)], prior).astype(np.float32)\n"
            "    return tr_enc, va_enc, te_enc\n\n"
            "skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)\n"
            "DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
            "oof_rmlp = np.zeros(len(y), dtype=np.float64)\n"
            "test_rmlp = np.zeros(len(X_te_base), dtype=np.float64)\n"
            "fold_aucs = []\n\n"
            "for fold, (tr_idx, va_idx) in enumerate(skf.split(X_base, y)):\n"
            "    t0 = time.time()\n"
            "    y_tr, y_va = y[tr_idx], y[va_idx]\n"
            "    X_tr = X_base.iloc[tr_idx].copy().reset_index(drop=True)\n"
            "    X_va = X_base.iloc[va_idx].copy().reset_index(drop=True)\n"
            "    X_te = X_te_base.copy().reset_index(drop=True)\n\n"
            "    # Strictly inductive per-fold mi_log_freq\n"
            "    mi_fmap = X_tr['monthly_income'].value_counts()\n"
            "    X_tr['mi_log_freq'] = np.log1p(X_tr['monthly_income'].map(mi_fmap).fillna(0)).astype(np.float32)\n"
            "    X_va['mi_log_freq'] = np.log1p(X_va['monthly_income'].map(mi_fmap).fillna(0)).astype(np.float32)\n"
            "    X_te['mi_log_freq'] = np.log1p(X_te['monthly_income'].map(mi_fmap).fillna(0)).astype(np.float32)\n\n"
            "    # Vectorized inner-10-fold heavily smoothed exact-value TE\n"
            "    inner_skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=700 + fold)\n"
            "    inner_splits = list(inner_skf.split(X_tr, y_tr))\n"
            "    for col in TE_COLS:\n"
            "        sm = 80.0 if col == 'monthly_income' else 40.0\n"
            "        tr_te, va_te, te_te = compute_inner_10fold_te(\n"
            "            X_tr[col].values, y_tr, X_va[col].values, X_te[col].values, sm, inner_splits\n"
            "        )\n"
            "        X_tr[f'{col}_te'] = tr_te\n"
            "        X_va[f'{col}_te'] = va_te\n"
            "        X_te[f'{col}_te'] = te_te\n\n"
            "    # Fit calibrated RealMLP-TD (use_ls=False!)\n"
            "    model = RealMLP_TD_Classifier(\n"
            "        device=DEVICE,\n"
            "        random_state=42 + fold,\n"
            "        val_metric_name='cross_entropy',\n"
            "        use_ls=False,\n"
            "        n_ens=8,\n"
            "        n_epochs=20,\n"
            "        batch_size=1024,\n"
            "        use_early_stopping=True,\n"
            "        early_stopping_additive_patience=5,\n"
            "        lr=0.04,\n"
            "        wd=0.02,\n"
            "        verbosity=0,\n"
            "    )\n"
            "    model.fit(X_tr, y_tr, X_va, y_va)\n"
            "    va_p = model.predict_proba(X_va)[:, 1]\n"
            "    te_p = model.predict_proba(X_te)[:, 1]\n"
            "    oof_rmlp[va_idx] = va_p\n"
            "    test_rmlp += te_p / 5.0\n"
            "    a = roc_auc_score(y_va, va_p)\n"
            "    ll = log_loss(y_va, va_p)\n"
            "    lo = logit(np.clip(va_p, 1e-6, 1 - 1e-6))\n"
            "    fold_aucs.append(a)\n"
            "    print(f'[RealMLP-Exact F{fold}] AUC={a:.6f} | LL={ll:.6f} | logit={lo.mean():+.3f}±{lo.std():.3f} ({time.time()-t0:.1f}s)', flush=True)\n"
            "    del model, X_tr, X_va, X_te\n"
            "    gc.collect()\n"
            "    if torch.cuda.is_available():\n"
            "        torch.cuda.empty_cache()\n\n"
            "np.save(OUT_DIR / 'oof_realmlp_exact_gpu.npy', oof_rmlp.astype(np.float32))\n"
            "np.save(OUT_DIR / 'test_realmlp_exact_gpu.npy', test_rmlp.astype(np.float32))\n"
            "print(f'>>> realmlp_exact_gpu | Pooled AUC={roc_auc_score(y, oof_rmlp):.6f} | Mean={np.mean(fold_aucs):.6f}±{np.std(fold_aucs):.6f} | PR={average_precision_score(y, oof_rmlp):.6f} | LL={log_loss(y, oof_rmlp):.6f}', flush=True)\n"
            "sub = pd.DataFrame({'id': test_id, 'attrition': np.clip(test_rmlp, 1e-6, 1 - 1e-6)})\n"
            "sub.to_csv(OUT_DIR / 'realmlp_exact_gpu_submission.csv', index=False)\n"
            "sub.to_csv(OUT_DIR / 'submission.csv', index=False)\n"
            "print('Saved oof/test_realmlp_exact_gpu.npy and submission.csv', flush=True)\n"
        ),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 4,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "cells": cells,
    }
    (OUT_DIR / "model.ipynb").write_text(json.dumps(nb, indent=2))
    meta = {
        "id": "shivamgravity/pgs-s6e12-realmlp-exact-gpu",
        "title": "pgs-s6e12-realmlp-exact-gpu",
        "code_file": "model.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "dataset_sources": [],
        "competition_sources": ["playground-series-s6e12"],
        "kernel_sources": [],
        "model_sources": [],
    }
    (OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print("Built realmlp_exact_gpu/model.ipynb and kernel-metadata.json!")


if __name__ == "__main__":
    build()
