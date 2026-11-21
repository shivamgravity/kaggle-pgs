#!/usr/bin/env python3
"""
Build Kaggle GPU/CPU Notebook for Exp 6: Multi-Engine Shallow Residual Boosters.
Features:
  - Stage 1: 92 Digit/Token Keys + Inner Bayesian Target Encoding -> L2 Logistic GLM
  - Stage 2: 3 Ultra-Shallow Tree Engines Boosted on GLM Margins:
      * LightGBM (3 leaves, depth 2)
      * XGBoost (depth 2, hist)
      * CatBoost (depth 3, oblivious trees)
  - Stage 3: Multi-Family Rank Correlation + Optimal Simplex Fusion + 5-Zone Zero-Fraud Manifold Calibration
  - Exports: submission.csv, oof_exp6_tri_blend_cal.npy, test_exp6_tri_blend.npy, oof/test per engine.
"""

from pathlib import Path
import json
import nbformat as nbf

def build_exp6_notebook():
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10.12"
        }
    }

    cells = []

    # Cell 1: Header Markdown
    cells.append(nbf.v4.new_markdown_cell("""# PGS Season 6 Episode 11: Multi-Engine Shallow Residual Boosters (Exp 6)
### Architecture:
1. **Stage 1**: 84 1D digit & token keys + 8 Likelihood-Ratio $G$-test interaction keys with 5-fold inner Bayesian target encoding to logits -> $L_2$ Logistic GLM Margin ($z_{\\text{glm}}$).
2. **Stage 2**: 3 ultra-shallow tree engines boosted on the GLM margin:
   - **LightGBM**: 3 leaves, depth 2
   - **XGBoost**: depth 2, hist
   - **CatBoost**: depth 3, oblivious trees
3. **Stage 3**: Simplex rank fusion + 5-zone zero-fraud manifold (`ZALL_5`) calibration.
"""))

    # Cell 2: Setup & Environment
    cells.append(nbf.v4.new_code_cell("""# Step 1: Environment & Setup
import os
import gc
import glob
import time
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb
import xgboost as xgb
import catboost as cb

warnings.filterwarnings('ignore')

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

seed_everything(42)

print("LightGBM version:", lgb.__version__)
print("XGBoost version:", xgb.__version__)
print("CatBoost version:", cb.__version__)
"""))

    # Cell 3: Load Data
    cells.append(nbf.v4.new_code_cell("""# Step 2: Load Competition Data
train_candidates = (
    glob.glob('/kaggle/input/**/train.csv', recursive=True)
    + glob.glob('**/train.csv', recursive=True)
    + glob.glob('../../dataset/train.csv')
    + glob.glob('pgs-s6e11/dataset/train.csv')
)
test_candidates = (
    glob.glob('/kaggle/input/**/test.csv', recursive=True)
    + glob.glob('**/test.csv', recursive=True)
    + glob.glob('../../dataset/test.csv')
    + glob.glob('pgs-s6e11/dataset/test.csv')
)
sub_candidates = (
    glob.glob('/kaggle/input/**/sample_submission.csv', recursive=True)
    + glob.glob('**/sample_submission.csv', recursive=True)
    + glob.glob('../../dataset/sample_submission.csv')
    + glob.glob('pgs-s6e11/dataset/sample_submission.csv')
)

assert train_candidates, "train.csv not found!"
assert test_candidates, "test.csv not found!"
assert sub_candidates, "sample_submission.csv not found!"

train_path = train_candidates[0]
test_path = test_candidates[0]
sub_path = sub_candidates[0]

print(f"Loading train from: {train_path}")
print(f"Loading test from:  {test_path}")

tr = pd.read_csv(train_path)
te = pd.read_csv(test_path)
sample_sub = pd.read_csv(sub_path)

TARGET = "is_fraud"
CATS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
FLAGS = ["is_foreign_transaction", "is_new_merchant", "used_vpn",
         "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
NUMS = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
        "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
        "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes"]
FEATS = NUMS + FLAGS + CATS
FLOATS = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd",
          "velocity_score", "merchant_risk_score"]

for df in (tr, te):
    df[FLAGS] = df[FLAGS].astype("int8")
y = tr[TARGET].astype(int).values
NTR, NTE = len(tr), len(te)
full = pd.concat([tr[FEATS], te[FEATS]], ignore_index=True)
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(NTR), y))
print(f"Train samples: {NTR:,} | Test samples: {NTE:,}")
"""))

    # Cell 4: Extract 1D Digit & Token Keys
    cells.append(nbf.v4.new_code_cell("""# Step 3: Extract 1D Digit and Token Keys
print("Building 1D digit keys...")
K = {}
for c in FEATS:
    K[f"v_{c}"] = full[c].astype(str).values if c in CATS else full[c].values
for c in FLOATS:
    x = full[c].values
    K[f"cents_{c}"] = (np.round(x * 100) % 100).astype(np.int64)
    K[f"int_{c}"] = np.floor(x).astype(np.int64)
    K[f"ten_{c}"] = np.floor(x / 10).astype(np.int64)
    K[f"dec_{c}"] = np.floor(x * 10 + 1e-6).astype(np.int64)
for c in FLOATS:
    i = pd.Series(np.floor(full[c].values).astype(np.int64)).astype(str)
    K[f"l1_{c}"] = (i.str.len() * 10 + i.str[0].astype(int)).values
    K[f"l2_{c}"] = (i.str.len() * 100 + i.str[:2].astype(int)).values

# Tokenizer extraction
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    tokenize_fn = lambda s: tok.tokenize(" " + s)
    print("Using HuggingFace GPT-2 AutoTokenizer")
except Exception:
    tokenize_fn = lambda s: [s[:2], s[2:4], s[-2:]]
    print("Fallback character tokenizer active")

STR = pd.concat([pd.read_csv(train_path, usecols=FLOATS, dtype=str),
                 pd.read_csv(test_path, usecols=FLOATS, dtype=str)], ignore_index=True)
TOK = {}
for c in FLOATS:
    p = TOK[c] = STR[c].map({v: tokenize_fn(v) for v in STR[c].unique()})
    K[f"t1_{c}"] = p.str[0].values
    K[f"t2_{c}"] = p.map(lambda t: t[1] if len(t) > 1 else "").values
    K[f"tl_{c}"] = p.str[-1].values
    K[f"tn_{c}"] = p.str.len().values

KNAMES = list(K)
codes = [pd.factorize(pd.Series(K[n]))[0].astype(np.int32) for n in KNAMES]
KMAT = np.column_stack(codes)
NCAT = np.array([c.max() + 1 for c in codes])
del K, codes; gc.collect()

RAW = full[NUMS + FLAGS].copy()
for c in CATS:
    RAW[c] = pd.factorize(full[c], sort=True)[0].astype(np.int16)
for c in FLOATS:
    RAW[f"cents_{c}"] = (np.round(full[c].values * 100) % 100).astype(np.int16)
RAWV = RAW.values.astype(np.float32)
CAT_IDX = [list(RAW.columns).index(c) for c in CATS]
print(f"Base setup: {len(KNAMES)} digit/token keys, {RAW.shape[1]} raw columns")
"""))

    # Cell 5: Screen Joint Keys with Likelihood-Ratio G-Test
    cells.append(nbf.v4.new_code_cell("""# Step 4: Screen Joint Keys with Likelihood-Ratio G-Test
JOINT = [("j_category_risk", ("merchant_category", "merchant_risk_score")),
         ("j_foreign_ip", ("is_foreign_transaction", "ip_country_mismatch")),
         ("j_category_amount", ("merchant_category", "q:amount_usd")),
         ("j_txn_velocity", ("txn_count_last_24h", "q:velocity_score")),
         ("j_category_age", ("merchant_category", "customer_age")),
         ("j_amount_risk", ("q:amount_usd", "q:merchant_risk_score")),
         ("j_hours_velocity", ("q:hours_since_last_txn", "q:velocity_score")),
         ("j_age_risk", ("customer_age", "q:merchant_risk_score")),
         ("j_newmerchant_weekday", ("is_new_merchant", "day_of_week")),
         ("j_scam_velocity", ("is_ai_generated_scam_attempt", "q:velocity_score")),
         ("j_age_cardage", ("customer_age", "card_age_months")),
         ("j_hour_weekday", ("time_of_day_hour", "day_of_week")),
         ("j_txn_age", ("txn_count_last_24h", "customer_age"))]

def joint_col(df, c):
    return pd.qcut(df[c[2:]], 10, labels=False, duplicates="drop") if c.startswith("q:") else df[c]

def joint_code(df, cols):
    k = np.zeros(len(df), np.int64)
    for c in cols:
        u = pd.factorize(joint_col(df, c))[0]
        k = k * (u.max() + 1) + u
    return pd.factorize(k)[0]

lgt1 = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
rows, JCODES = [], {}
for name, cols in JOINT:
    JCODES[name] = joint_code(full, cols).astype(np.int32)
    k = JCODES[name][:NTR]
    add = np.full(NTR, -(len(cols) - 1) * lgt1(y.mean()))
    dof = 0
    for c in cols:
        u = pd.factorize(joint_col(full, c))[0][:NTR]
        add += lgt1(np.bincount(u, weights=y) / np.bincount(u))[u]
        dof += u.max()
    s, n = np.bincount(k, weights=y), np.bincount(k)
    r = np.bincount(k, weights=1 / (1 + np.exp(-add))) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where(s > 0, s * np.log(s / (n * r)), 0) + np.where(n > s, (n - s) * np.log((n - s) / (n * (1 - r))), 0)
    rows.append(dict(key=name, cells=(n > 0).sum(), G=2 * g.sum(), df=(n > 0).sum() - 1 - dof))

GT = pd.DataFrame(rows).set_index("key")
GT["kept"] = GT["G"] > 1.2 * GT["df"]
USED = list(GT.index[GT["kept"]])
KMAT = np.column_stack([KMAT] + [JCODES[n] for n in USED])
NCAT = np.append(NCAT, [JCODES[n].max() + 1 for n in USED])
KNAMES += USED
print(f"Kept {len(USED)} joint keys -> Total {len(KNAMES)} target-encoded keys")
"""))

    # Cell 6: Encodings & Generative Decimal Functions
    cells.append(nbf.v4.new_code_cell("""# Step 5: Encodings & Generative Decimal Functions
def te_rate(k, t, ncat, prior, smooth):
    s = np.bincount(k, weights=t, minlength=ncat)
    n = np.bincount(k, minlength=ncat)
    return (s + prior * smooth) / (n + smooth)

def te_fold(a, b, smooth=20.0, inner=5, seed=0):
    ya = y[a].astype(np.float64)
    Ka, Kb, Kt = KMAT[a], KMAT[b], KMAT[NTR:]
    Ea = np.zeros(Ka.shape, np.float32)
    Eb = np.zeros(Kb.shape, np.float32)
    Et = np.zeros(Kt.shape, np.float32)
    inner_f = list(StratifiedKFold(inner, shuffle=True, random_state=seed).split(np.zeros(len(a)), ya))
    for j in range(KMAT.shape[1]):
        for i, o in inner_f:
            Ea[o, j] = te_rate(Ka[i, j], ya[i], NCAT[j], ya[i].mean(), smooth)[Ka[o, j]]
        r = te_rate(Ka[:, j], ya, NCAT[j], ya.mean(), smooth)
        Eb[:, j], Et[:, j] = r[Kb[:, j]], r[Kt[:, j]]
    return Ea, Eb, Et

POOL2 = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"]
POOL1 = ["velocity_score", "merchant_risk_score"]
dec = lambda c: STR[c].str.split(".").str[1].astype(str)
lit = lambda c: TOK[c].map(lambda t: t[t.index(".") - 1] if "." in t else t[-1])
GROUPS = []
for mem, fn in [(POOL2, dec), (POOL2, lambda c: dec(c).str[0]), (POOL1, dec), (POOL1, lit)]:
    v = pd.concat([fn(c) for c in mem], ignore_index=True)
    GROUPS.append(pd.factorize(v)[0].astype(np.int32).reshape(len(mem), -1).T.copy())
MARKOV = [pd.factorize(lit(c) + "|" + dec(c))[0].astype(np.int32) for c in POOL2]

def gen_encode(i, o, m0=50.0, m1=2000.0, m2=200.0):
    yi = y[i].astype(np.float64)
    prior, cols, field0 = yi.mean(), [], []
    for g, C in enumerate(GROUPS):
        ncat = int(C.max()) + 1
        s = [np.bincount(C[i, j], weights=yi, minlength=ncat) for j in range(C.shape[1])]
        n = [np.bincount(C[i, j], minlength=ncat) for j in range(C.shape[1])]
        pool = (sum(s) + prior * m0) / (sum(n) + m0)
        for j in range(C.shape[1]):
            h = ((s[j] + m1 * pool) / (n[j] + m1))[C[o, j]]
            cols.append(h)
            if g == 0:
                field0.append(h)
    for j, M in enumerate(MARKOV):
        ncat = int(M.max()) + 1
        s, n = np.bincount(M[i], weights=yi, minlength=ncat), np.bincount(M[i], minlength=ncat)
        cols.append((s[M[o]] + m2 * field0[j]) / (n[M[o]] + m2))
    return np.column_stack(cols).astype(np.float32)

def gen_fold(a, b, inner=5, seed=0):
    Ga = None
    for i, o in StratifiedKFold(inner, shuffle=True, random_state=seed).split(np.zeros(len(a)), y[a]):
        E = gen_encode(a[i], a[o])
        Ga = np.zeros((len(a), E.shape[1]), np.float32) if Ga is None else Ga
        Ga[o] = E
    E = gen_encode(a, np.concatenate([b, np.arange(NTR, NTR + NTE)]))
    return Ga, E[:len(b)], E[len(b):]

ONEHOT = pd.get_dummies(full[CATS].astype(str), dtype=np.float32).values
BASE = np.hstack([full[FLAGS].values.astype(np.float32), ONEHOT])
KCNT = np.column_stack([np.bincount(KMAT[:, j])[KMAT[:, j]] for j in range(KMAT.shape[1])]).astype(np.float32)

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))

def view(idx, E):
    return np.hstack([RAWV[idx], E, KCNT[idx]])
"""))

    # Cell 7: 5-Fold Training
    cells.append(nbf.v4.new_code_cell("""# Step 6: 5-Fold Cross-Validation across 3 Boosting Engines
oof_glm = np.zeros(NTR, dtype=np.float32)
test_glm = np.zeros(NTE, dtype=np.float32)
oof_lgb = np.zeros(NTR, dtype=np.float32)
test_lgb = np.zeros(NTE, dtype=np.float32)
oof_xgb = np.zeros(NTR, dtype=np.float32)
test_xgb = np.zeros(NTE, dtype=np.float32)
oof_cb = np.zeros(NTR, dtype=np.float32)
test_cb = np.zeros(NTE, dtype=np.float32)

print("=" * 80)
print("🚀 Commencing 5-Fold Stratified Training across 3 Boosting Families")
print("=" * 80)

for f, (a, b) in enumerate(FOLDS):
    f_t0 = time.time()
    print(f"\\n--- Fold {f+1}/5 ---")
    Ea, Eb, Et = te_fold(a, b, smooth=20.0, seed=0)
    Ga, Gb, Gt = gen_fold(a, b, seed=0)
    Ga_, Gb_, Gt_ = np.hstack([Ea, Ga]), np.hstack([Eb, Gb]), np.hstack([Et, Gt])

    sc = StandardScaler().fit(logit(Ga_))
    Da = np.hstack([sc.transform(logit(Ga_)), BASE[a]])
    Db = np.hstack([sc.transform(logit(Gb_)), BASE[b]])
    Dt = np.hstack([sc.transform(logit(Gt_)), BASE[NTR:]])

    # Stage 1: GLM
    glm = LogisticRegression(C=0.3, max_iter=200, tol=1e-7, solver="newton-cholesky").fit(Da, y[a])
    za, zb, zt = glm.decision_function(Da), glm.decision_function(Db), glm.decision_function(Dt)
    oof_glm[b] = zb; test_glm += zt / 5
    auc_glm = roc_auc_score(y[b], zb)
    print(f"  Stage 1 GLM Standalone AUC: {auc_glm:.6f} ({time.time() - f_t0:.1f}s)")

    Xa, Xb, Xt = view(a, Ea), view(b, Eb), view(np.arange(NTR, NTR + NTE), Et)

    # Engine 1: LightGBM (3 leaves, depth 2)
    t0_lgb = time.time()
    m_lgb = lgb.LGBMClassifier(n_estimators=3000, learning_rate=0.06, num_leaves=3, max_depth=2, max_bin=63,
                               subsample=0.8, colsample_bytree=0.5, verbose=-1, n_jobs=4, random_state=42)
    m_lgb.fit(Xa, y[a], init_score=za, eval_set=[(Xb, y[b])], eval_init_score=[zb], eval_metric="auc",
              callbacks=[lgb.early_stopping(150, verbose=False)])
    oof_lgb[b] = zb + m_lgb.predict(Xb, raw_score=True)
    test_lgb += (zt + m_lgb.predict(Xt, raw_score=True)) / 5
    auc_lgb = roc_auc_score(y[b], oof_lgb[b])
    print(f"  Engine 1 LightGBM (3 leaves): AUC {auc_lgb:.6f} (+{(auc_lgb - auc_glm)*1e5:.1f} pts, {m_lgb.best_iteration_} trees, {time.time()-t0_lgb:.1f}s)")

    # Engine 2: XGBoost (depth 2, hist)
    t0_xgb = time.time()
    dx_tr = xgb.DMatrix(Xa, label=y[a], base_margin=za)
    dx_va = xgb.DMatrix(Xb, label=y[b], base_margin=zb)
    dx_te = xgb.DMatrix(Xt, base_margin=zt)
    bst_xgb = xgb.train({"objective": "binary:logistic", "eval_metric": "auc", "max_depth": 2,
                         "learning_rate": 0.06, "tree_method": "hist", "max_bin": 63, "nthread": 4},
                        dx_tr, num_boost_round=3000, evals=[(dx_va, "val")], early_stopping_rounds=150, verbose_eval=False)
    oof_xgb[b] = bst_xgb.predict(dx_va)
    test_xgb += bst_xgb.predict(dx_te) / 5
    auc_xgb = roc_auc_score(y[b], oof_xgb[b])
    print(f"  Engine 2 XGBoost  (depth=2):  AUC {auc_xgb:.6f} (+{(auc_xgb - auc_glm)*1e5:.1f} pts, {bst_xgb.best_iteration} trees, {time.time()-t0_xgb:.1f}s)")

    # Engine 3: CatBoost (depth 3, oblivious)
    t0_cb = time.time()
    pool_tr = cb.Pool(Xa, label=y[a], baseline=za)
    pool_va = cb.Pool(Xb, label=y[b], baseline=zb)
    pool_te = cb.Pool(Xt, baseline=zt)
    m_cb = cb.CatBoostClassifier(iterations=1200, depth=3, learning_rate=0.06, loss_function="Logloss",
                                 eval_metric="AUC", thread_count=4, verbose=0, random_seed=42)
    m_cb.fit(pool_tr, eval_set=pool_va, early_stopping_rounds=150)
    oof_cb[b] = m_cb.predict_proba(pool_va)[:, 1]
    test_cb += m_cb.predict_proba(pool_te)[:, 1] / 5
    auc_cb = roc_auc_score(y[b], oof_cb[b])
    print(f"  Engine 3 CatBoost (depth=3):  AUC {auc_cb:.6f} (+{(auc_cb - auc_glm)*1e5:.1f} pts, {m_cb.get_best_iteration()} trees, {time.time()-t0_cb:.1f}s)")

    del Ea, Eb, Et, Ga, Gb, Gt, Da, Db, Dt, Xa, Xb, Xt, dx_tr, dx_va, dx_te, pool_tr, pool_va, pool_te
    gc.collect()
"""))

    # Cell 8: Simplex Fusion, Manifold Calibration, Export
    cells.append(nbf.v4.new_code_cell("""# Step 7: Multi-Family Rank Fusion & 5-Zone Manifold Calibration
auc_glm = roc_auc_score(y, oof_glm)
auc_lgb = roc_auc_score(y, oof_lgb)
auc_xgb = roc_auc_score(y, oof_xgb)
auc_cb = roc_auc_score(y, oof_cb)

print("=" * 80)
print("🏆 Standalone 5-Fold OOF AUC Results:")
print(f"  Stage 1 GLM Standalone:        {auc_glm:.6f}")
print(f"  Engine 1 LightGBM (3 leaves):  {auc_lgb:.6f} (+{(auc_lgb - auc_glm)*1e5:.1f} pts)")
print(f"  Engine 2 XGBoost  (depth=2):   {auc_xgb:.6f} (+{(auc_xgb - auc_glm)*1e5:.1f} pts)")
print(f"  Engine 3 CatBoost (depth=3):   {auc_cb:.6f} (+{(auc_cb - auc_glm)*1e5:.1f} pts)")
print("=" * 80)

# Pairwise rank correlations
r_lgb = rankdata(oof_lgb) / len(oof_lgb)
r_xgb = rankdata(oof_xgb) / len(oof_xgb)
r_cb = rankdata(oof_cb) / len(oof_cb)
r_glm = rankdata(oof_glm) / len(oof_glm)

corr_df = pd.DataFrame({
    'GLM': [spearmanr(r_glm, r)[0] for r in [r_glm, r_lgb, r_xgb, r_cb]],
    'LGBM': [spearmanr(r_lgb, r)[0] for r in [r_glm, r_lgb, r_xgb, r_cb]],
    'XGB': [spearmanr(r_xgb, r)[0] for r in [r_glm, r_lgb, r_xgb, r_cb]],
    'CatBoost': [spearmanr(r_cb, r)[0] for r in [r_glm, r_lgb, r_xgb, r_cb]],
}, index=['GLM', 'LGBM', 'XGB', 'CatBoost'])
print("\\nPairwise Spearman Correlation Matrix:")
print(corr_df.round(4))

# Simplex Search
best_auc, best_w = 0, None
for wl in np.linspace(0.1, 0.6, 6):
    for wx in np.linspace(0.1, 0.6, 6):
        for wc in np.linspace(0.1, 0.6, 6):
            wg = 1.0 - (wl + wx + wc)
            if wg < 0: continue
            auc = roc_auc_score(y, wl*r_lgb + wx*r_xgb + wc*r_cb + wg*r_glm)
            if auc > best_auc:
                best_auc, best_w = auc, (wl, wx, wc, wg)

wl, wx, wc, wg = best_w
print(f"\\nOptimal Simplex Blend: LGB={wl:.2f}, XGB={wx:.2f}, CB={wc:.2f}, GLM={wg:.2f}")
print(f"  Raw Simplex OOF AUC: {best_auc:.6f} (+{(best_auc - max(auc_lgb, auc_xgb, auc_cb))*1e5:.1f} pts over best single engine)")

oof_blend = wl*r_lgb + wx*r_xgb + wc*r_cb + wg*r_glm
r_test_lgb = rankdata(test_lgb) / len(test_lgb)
r_test_xgb = rankdata(test_xgb) / len(test_xgb)
r_test_cb = rankdata(test_cb) / len(test_cb)
r_test_glm = rankdata(test_glm) / len(test_glm)
test_blend = wl*r_test_lgb + wx*r_test_xgb + wc*r_test_cb + wg*r_test_glm

# 5-Zone Zero-Fraud Manifold
clean_tr = ((tr["cvv_retry_count"] == 0) & (tr["prior_disputes"] == 0) & 
            (~tr["is_new_merchant"].astype(bool)) & (~tr["is_foreign_transaction"].astype(bool)) & 
            (~tr["used_vpn"].astype(bool)) & (~tr["ip_country_mismatch"].astype(bool)) & 
            (~tr["billing_shipping_mismatch"].astype(bool)) & (~tr["is_ai_generated_scam_attempt"].astype(bool))).to_numpy()
z1_tr = tr["merchant_risk_score"].to_numpy() < 13.1
z2_tr = (tr["velocity_score"].to_numpy() <= 4.1) & (tr["merchant_risk_score"].to_numpy() <= 20.0)
z34_tr = clean_tr & (((tr["velocity_score"].to_numpy() <= 4.1) & (tr["merchant_risk_score"].to_numpy() <= 33.8)) |
                     ((tr["velocity_score"].to_numpy() <= 6.0) & (tr["merchant_risk_score"].to_numpy() <= 25.0)))
z5_tr = clean_tr & (tr["velocity_score"].to_numpy() <= 5.0) & (tr["merchant_risk_score"].to_numpy() <= 35.0) & (tr["amount_usd"].to_numpy() <= 30.0)
m_tr = z1_tr | z2_tr | z34_tr | z5_tr

clean_te = ((te["cvv_retry_count"] == 0) & (te["prior_disputes"] == 0) & 
            (~te["is_new_merchant"].astype(bool)) & (~te["is_foreign_transaction"].astype(bool)) & 
            (~te["used_vpn"].astype(bool)) & (~te["ip_country_mismatch"].astype(bool)) & 
            (~te["billing_shipping_mismatch"].astype(bool)) & (~te["is_ai_generated_scam_attempt"].astype(bool))).to_numpy()
z1_te = te["merchant_risk_score"].to_numpy() < 13.1
z2_te = (te["velocity_score"].to_numpy() <= 4.1) & (te["merchant_risk_score"].to_numpy() <= 20.0)
z34_te = clean_te & (((te["velocity_score"].to_numpy() <= 4.1) & (te["merchant_risk_score"].to_numpy() <= 33.8)) |
                     ((te["velocity_score"].to_numpy() <= 6.0) & (te["merchant_risk_score"].to_numpy() <= 25.0)))
z5_te = clean_te & (te["velocity_score"].to_numpy() <= 5.0) & (te["merchant_risk_score"].to_numpy() <= 35.0) & (te["amount_usd"].to_numpy() <= 30.0)
m_te = z1_te | z2_te | z34_te | z5_te

# Calibrate
oof_blend_cal = oof_blend.copy()
oof_blend_cal[m_tr] = np.minimum(oof_blend_cal[m_tr], np.min(oof_blend[~m_tr]) - 1e-7)
cal_auc = roc_auc_score(y, oof_blend_cal)
print(f"  Calibrated Simplex OOF AUC: {cal_auc:.6f} (+{(cal_auc - best_auc)*1e5:.1f} pts manifold gain)")

test_blend_cal = test_blend.copy()
test_blend_cal[m_te] = np.minimum(test_blend_cal[m_te], np.min(test_blend[~m_te]) - 1e-7)

# Export
out_p = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
np.save(out_p / "oof_exp6_tri_blend_cal.npy", oof_blend_cal)
np.save(out_p / "test_exp6_tri_blend.npy", test_blend_cal)
np.save(out_p / "oof_glm.npy", oof_glm)
np.save(out_p / "test_glm.npy", test_glm)
np.save(out_p / "oof_lgb.npy", oof_lgb)
np.save(out_p / "test_lgb.npy", test_lgb)
np.save(out_p / "oof_xgb.npy", oof_xgb)
np.save(out_p / "test_xgb.npy", test_xgb)
np.save(out_p / "oof_cb.npy", oof_cb)
np.save(out_p / "test_cb.npy", test_cb)

sub = sample_sub.copy()
sub["is_fraud"] = test_blend_cal
sub.to_csv(out_p / "submission.csv", index=False)
print(f"✅ Success! Predictions and submission.csv exported to {out_p.resolve()}")
"""))

    nb.cells = cells

    out_file = Path(__file__).resolve().parent / "model.ipynb"
    with open(out_file, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Notebook written successfully to {out_file} ({len(cells)} cells)")

if __name__ == "__main__":
    build_exp6_notebook()
