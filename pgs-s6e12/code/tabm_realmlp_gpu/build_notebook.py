#!/usr/bin/env python3
"""
Builds model.ipynb for Kaggle GPU execution:
5-Fold TabM_D_Classifier + RealMLP_TD_Classifier on PGS-S6E12 (raw 27 features,
identical StratifiedKFold(5, shuffle=True, random_state=42) split).
"""

import json
from pathlib import Path


def make_code_cell(src: str) -> dict:
    lines = src.splitlines(keepends=True)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def make_md_cell(src: str) -> dict:
    lines = src.splitlines(keepends=True)
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def build_notebook():
    cells = [
        make_md_cell(
            "# PGS-S6E12: 5-Fold Neural Diversity Suite (TabM-D + RealMLP-TD on GPU)\n\n"
            "Trains strictly out-of-fold **TabM-D** and **RealMLP-TD** on the raw 27 features "
            "using the exact project `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` split.\n"
            "Exports `oof_tabm_gpu.npy`, `test_tabm_gpu.npy`, `oof_realmlp_gpu.npy`, `test_realmlp_gpu.npy`, "
            "and `submission.csv` to `/kaggle/working/`."
        ),
        make_code_cell(
            "# Step 0: Install PyTabKit\n"
            "import subprocess, sys\n"
            "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'pytabkit'])\n"
            "print('PyTabKit installed successfully.')\n"
        ),
        make_code_cell(
            "# Step 1: Imports, Device & Path Discovery\n"
            "import gc\n"
            "import os\n"
            "import time\n"
            "import random\n"
            "import warnings\n"
            "from pathlib import Path\n\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import torch\n"
            "from scipy.special import logit, expit\n"
            "from sklearn.metrics import roc_auc_score, average_precision_score, log_loss\n"
            "from sklearn.model_selection import StratifiedKFold\n"
            "from pytabkit import TabM_D_Classifier, RealMLP_TD_Classifier\n\n"
            "warnings.filterwarnings('ignore')\n"
            "print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())\n"
            "if torch.cuda.is_available():\n"
            "    print('GPU:', torch.cuda.get_device_name(0))\n\n"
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
            "# Step 2: Load Data & Prepare Clean 27-Feature Schema\n"
            "train_df = pd.read_csv(DATA_DIR / 'train.csv')\n"
            "test_df = pd.read_csv(DATA_DIR / 'test.csv')\n"
            "sample_sub = pd.read_csv(DATA_DIR / 'sample_submission.csv')\n\n"
            "y = (train_df['attrition'] == 'Yes').astype(np.int64).values\n"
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
            "    cats = sorted(X[c].astype(str).unique())\n"
            "    X[c] = pd.Categorical(X[c].astype(str), categories=cats)\n"
            "    X_test[c] = pd.Categorical(X_test[c].astype(str), categories=cats)\n\n"
            "print(f'X: {X.shape}, X_test: {X_test.shape}, pos_rate: {y.mean():.6f}')\n"
            "skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)\n"
            "DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
        ),
        make_code_cell(
            "# Step 3: 5-Fold TabM-D Training\n"
            "oof_tabm = np.zeros(len(X), dtype=np.float64)\n"
            "test_tabm = np.zeros(len(X_test), dtype=np.float64)\n"
            "tabm_fold_aucs = []\n\n"
            "for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):\n"
            "    t0 = time.time()\n"
            "    model = TabM_D_Classifier(\n"
            "        device=DEVICE,\n"
            "        random_state=42 + fold,\n"
            "        val_metric_name='cross_entropy',\n"
            "        tabm_k=32,\n"
            "        batch_size=1024,\n"
            "        lr=0.002,\n"
            "        weight_decay=0.01,\n"
            "        n_epochs=25,\n"
            "        patience=6,\n"
            "        allow_amp=True,\n"
            "        verbosity=0,\n"
            "    )\n"
            "    model.fit(X.iloc[tr_idx], y[tr_idx], X.iloc[va_idx], y[va_idx])\n"
            "    va_p = model.predict_proba(X.iloc[va_idx])[:, 1]\n"
            "    te_p = model.predict_proba(X_test)[:, 1]\n"
            "    oof_tabm[va_idx] = va_p\n"
            "    test_tabm += te_p / 5.0\n"
            "    f_auc = roc_auc_score(y[va_idx], va_p)\n"
            "    tabm_fold_aucs.append(f_auc)\n"
            "    print(f'[TabM Fold {fold}] AUC={f_auc:.6f} | LogLoss={log_loss(y[va_idx], va_p):.6f} ({time.time()-t0:.1f}s)')\n"
            "    del model\n"
            "    gc.collect()\n"
            "    if torch.cuda.is_available():\n"
            "        torch.cuda.empty_cache()\n\n"
            "print(f'>>> TabM-D 5-Fold Pooled AUC={roc_auc_score(y, oof_tabm):.6f} | PR={average_precision_score(y, oof_tabm):.6f} | LogLoss={log_loss(y, oof_tabm):.6f}')\n"
            "np.save(OUT_DIR / 'oof_tabm_gpu.npy', oof_tabm.astype(np.float32))\n"
            "np.save(OUT_DIR / 'test_tabm_gpu.npy', test_tabm.astype(np.float32))\n"
        ),
        make_code_cell(
            "# Step 4: 5-Fold RealMLP-TD Training\n"
            "oof_realmlp = np.zeros(len(X), dtype=np.float64)\n"
            "test_realmlp = np.zeros(len(X_test), dtype=np.float64)\n"
            "rmlp_fold_aucs = []\n\n"
            "for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):\n"
            "    t0 = time.time()\n"
            "    model = RealMLP_TD_Classifier(\n"
            "        device=DEVICE,\n"
            "        random_state=142 + fold,\n"
            "        val_metric_name='cross_entropy',\n"
            "        n_ens=8,\n"
            "        n_epochs=15,\n"
            "        batch_size=512,\n"
            "        use_early_stopping=True,\n"
            "        early_stopping_additive_patience=4,\n"
            "        lr=0.04,\n"
            "        wd=0.02,\n"
            "        verbosity=0,\n"
            "    )\n"
            "    model.fit(X.iloc[tr_idx], y[tr_idx], X.iloc[va_idx], y[va_idx])\n"
            "    va_p = model.predict_proba(X.iloc[va_idx])[:, 1]\n"
            "    te_p = model.predict_proba(X_test)[:, 1]\n"
            "    oof_realmlp[va_idx] = va_p\n"
            "    test_realmlp += te_p / 5.0\n"
            "    f_auc = roc_auc_score(y[va_idx], va_p)\n"
            "    rmlp_fold_aucs.append(f_auc)\n"
            "    print(f'[RealMLP Fold {fold}] AUC={f_auc:.6f} | LogLoss={log_loss(y[va_idx], va_p):.6f} ({time.time()-t0:.1f}s)')\n"
            "    del model\n"
            "    gc.collect()\n"
            "    if torch.cuda.is_available():\n"
            "        torch.cuda.empty_cache()\n\n"
            "print(f'>>> RealMLP-TD 5-Fold Pooled AUC={roc_auc_score(y, oof_realmlp):.6f} | PR={average_precision_score(y, oof_realmlp):.6f} | LogLoss={log_loss(y, oof_realmlp):.6f}')\n"
            "np.save(OUT_DIR / 'oof_realmlp_gpu.npy', oof_realmlp.astype(np.float32))\n"
            "np.save(OUT_DIR / 'test_realmlp_gpu.npy', test_realmlp.astype(np.float32))\n"
        ),
        make_code_cell(
            "# Step 5: Neural Blend Evaluation & Submission Export\n"
            "l_tabm = logit(np.clip(oof_tabm, 1e-6, 1 - 1e-6))\n"
            "l_rmlp = logit(np.clip(oof_realmlp, 1e-6, 1 - 1e-6))\n"
            "blend_oof = expit(0.5 * l_tabm + 0.5 * l_rmlp)\n"
            "blend_test = expit(0.5 * logit(np.clip(test_tabm, 1e-6, 1 - 1e-6)) + 0.5 * logit(np.clip(test_realmlp, 1e-6, 1 - 1e-6)))\n\n"
            "print(f'>>> Neural 50/50 Logit Blend OOF AUC={roc_auc_score(y, blend_oof):.6f} | LogLoss={log_loss(y, blend_oof):.6f}')\n\n"
            "sub = pd.DataFrame({'id': test_id, 'attrition': np.clip(blend_test, 1e-6, 1 - 1e-6)})\n"
            "assert len(sub) == len(sample_sub) and (sub['id'].values == sample_sub['id'].values).all()\n"
            "sub.to_csv(OUT_DIR / 'submission.csv', index=False)\n"
            "sub.to_csv(OUT_DIR / 'neural_tabm_realmlp_submission.csv', index=False)\n"
            "print('Saved submission.csv and OOF/test arrays to', OUT_DIR)\n"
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
