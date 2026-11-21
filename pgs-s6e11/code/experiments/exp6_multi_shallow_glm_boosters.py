"""
================================================================================
Experiment 6: Multi-Engine Shallow Residual Boosters (LGBM, XGBoost, CatBoost)
================================================================================
Architecture:
  Stage 1:
    - 84 1D digit & token keys + 8 screened joint interaction keys (Likelihood-Ratio G-test)
    - 5-fold inner Bayesian target encoding to logits
    - Generative decimal & Markov token likelihood encoding
    - L2-Regularized Logistic Regression on logits (C=0.3, solver='newton-cholesky')
    - Produces Stage 1 Margin z_glm (Standalone OOF AUC ~0.95047)

  Stage 2 (Shallow Multi-Family Boosters started from Stage 1 Margin):
    - Engine 1: LightGBM (num_leaves=3, max_depth=2, lr=0.03, colsample=0.5, subsample=0.8)
    - Engine 2: XGBoost (max_depth=2, lr=0.03, colsample=0.4, subsample=0.8, reg_lambda=1.0)
    - Engine 3: CatBoost (depth=3, lr=0.03, rsm=0.5, subsample=0.8, l2_leaf_reg=3.0)

  Stage 3:
    - Multi-family Rank Correlation Analysis
    - Optimal OOF Simplex Weighting
    - Zero-Fraud Manifold (ZALL_5) Calibration
    - Sovereign Peak Stack Integration Test (evaluating lift over 0.952636)
================================================================================
"""

import os, time, warnings, gc
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import xgboost as xgb
import catboost as cb
from tokenizers import Tokenizer

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "dataset"
OUT_DIR = ROOT_DIR / "code" / "experiments" / "exp6_output"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TOKENIZER_PATH = ROOT_DIR / "external_models" / "artifacts" / "gpt2-tokenizer.json"

T0 = time.time()
def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)

def main():
    log("🚀 Starting Exp 6: Multi-Engine Shallow Residual Boosters (LGBM + XGBoost + CatBoost)")

    # 1. Load Data
    tr = pd.read_csv(DATA_DIR / "train.csv")
    te = pd.read_csv(DATA_DIR / "test.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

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

    # 2. Extract 1D Digit Keys
    log("Building 1D digit keys...")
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

    # 3. Extract Token Keys
    log("Extracting GPT-2 token keys...")
    gpt2 = Tokenizer.from_file(str(TOKENIZER_PATH))
    STR = pd.concat([pd.read_csv(DATA_DIR / "train.csv", usecols=FLOATS, dtype=str),
                     pd.read_csv(DATA_DIR / "test.csv", usecols=FLOATS, dtype=str)], ignore_index=True)
    TOK = {}
    for c in FLOATS:
        p = TOK[c] = STR[c].map({v: gpt2.encode(" " + v).tokens for v in STR[c].unique()})
        K[f"t1_{c}"] = p.str[0].values
        K[f"t2_{c}"] = p.map(lambda t: t[1] if len(t) > 1 else "").values
        K[f"tl_{c}"] = p.str[-1].values
        K[f"tn_{c}"] = p.str.len().values

    KNAMES = list(K)
    codes = [pd.factorize(pd.Series(K[n]))[0].astype(np.int32) for n in KNAMES]
    KMAT = np.column_stack(codes)
    NCAT = np.array([c.max() + 1 for c in codes])
    del K, codes
    gc.collect()

    # 4. Raw View Matrix
    RAW = full[NUMS + FLAGS].copy()
    for c in CATS:
        RAW[c] = pd.factorize(full[c], sort=True)[0].astype(np.int16)
    for c in FLOATS:
        RAW[f"cents_{c}"] = (np.round(full[c].values * 100) % 100).astype(np.int16)
    RAWV = RAW.values.astype(np.float32)
    CAT_IDX = [list(RAW.columns).index(c) for c in CATS]
    log(f"Base setup: {len(KNAMES)} digit/token keys, {RAW.shape[1]} raw columns")

    # 5. Joint Keys Screened with G-Test
    log("Screening joint interaction keys with Likelihood-Ratio G-test...")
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
    log(f"Kept {len(USED)} joint keys -> Total {len(KNAMES)} target-encoded keys")

    # 6. Target Encoding & Generative Functions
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

    N_CPUS = min(os.cpu_count(), 8)

    # 7. Model Parameters (Ultra-shallow trees to avoid fitting noise)
    LGB_PARAMS = dict(
        n_estimators=10000,
        learning_rate=0.03,
        num_leaves=3,          # Davut Kursun finding: 3 leaves beats 4, 8, 16+ leaves
        max_depth=2,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        reg_lambda=1.0,
        max_bin=255,
        verbose=-1,
        n_jobs=N_CPUS,
        random_state=42
    )

    XGB_PARAMS = dict(
        objective="binary:logistic",
        eval_metric="auc",
        max_depth=2,           # 4 leaves maximum
        learning_rate=0.03,
        colsample_bytree=0.4,
        subsample=0.8,
        reg_lambda=1.0,
        gamma=1.0,
        tree_method="hist",
        nthread=N_CPUS,
        random_state=42
    )

    CB_PARAMS = dict(
        iterations=3500,
        depth=3,               # 8 leaves maximum (oblivious tree)
        learning_rate=0.03,
        loss_function="Logloss",
        eval_metric="AUC",
        rsm=0.5,
        subsample=0.8,
        l2_leaf_reg=3.0,
        thread_count=N_CPUS,
        random_seed=42,
        verbose=0
    )

    # 8. Out-of-Fold Arrays
    oof_glm = np.zeros(NTR, dtype=np.float32)
    test_glm = np.zeros(NTE, dtype=np.float32)

    oof_lgb = np.zeros(NTR, dtype=np.float32)
    test_lgb = np.zeros(NTE, dtype=np.float32)

    oof_xgb = np.zeros(NTR, dtype=np.float32)
    test_xgb = np.zeros(NTE, dtype=np.float32)

    oof_cb = np.zeros(NTR, dtype=np.float32)
    test_cb = np.zeros(NTE, dtype=np.float32)

    log("=" * 80)
    log("🏁 Commencing 5-Fold Stratified Training across 3 Boosting Engines")
    log("=" * 80)

    for f, (a, b) in enumerate(FOLDS):
        f_t0 = time.time()
        log(f"\n--- Fold {f+1}/5 ---")

        # In-fold encodings
        Ea, Eb, Et = te_fold(a, b, smooth=20.0, seed=0)
        Ga, Gb, Gt = gen_fold(a, b, seed=0)
        Ga_, Gb_, Gt_ = np.hstack([Ea, Ga]), np.hstack([Eb, Gb]), np.hstack([Et, Gt])

        # Stage 1: Logistic GLM
        sc = StandardScaler().fit(logit(Ga_))
        Da = np.hstack([sc.transform(logit(Ga_)), BASE[a]])
        Db = np.hstack([sc.transform(logit(Gb_)), BASE[b]])
        Dt = np.hstack([sc.transform(logit(Gt_)), BASE[NTR:]])

        glm = LogisticRegression(C=0.3, max_iter=200, tol=1e-7, solver="newton-cholesky").fit(Da, y[a])
        za = glm.decision_function(Da).astype(np.float32)
        zb = glm.decision_function(Db).astype(np.float32)
        zt = glm.decision_function(Dt).astype(np.float32)

        oof_glm[b] = zb
        test_glm += zt / len(FOLDS)
        auc_glm_f = roc_auc_score(y[b], zb)
        log(f"Fold {f+1} GLM Standalone AUC: {auc_glm_f:.6f} ({time.time() - f_t0:.1f}s)")

        # Prepare Tree View Matrices
        Xa = view(a, Ea)
        Xb = view(b, Eb)
        Xt = view(np.arange(NTR, NTR + NTE), Et)

        # Engine 1: LightGBM (num_leaves=3)
        lgb_t0 = time.time()
        m_lgb = lgb.LGBMClassifier(**LGB_PARAMS)
        m_lgb.fit(Xa, y[a], init_score=za, eval_set=[(Xb, y[b])], eval_init_score=[zb], eval_metric="auc",
                  categorical_feature=CAT_IDX, callbacks=[lgb.early_stopping(250, verbose=False)])
        it_lgb = m_lgb.best_iteration_
        oof_lgb[b] = zb + m_lgb.predict(Xb, raw_score=True)
        test_lgb += (zt + m_lgb.predict(Xt, raw_score=True)) / len(FOLDS)
        auc_lgb_f = roc_auc_score(y[b], oof_lgb[b])
        log(f"  Engine 1 LightGBM (3 leaves): AUC {auc_lgb_f:.6f} (+{(auc_lgb_f - auc_glm_f)*1e5:.1f} pts, {it_lgb} trees, {time.time() - lgb_t0:.1f}s)")

        # Engine 2: XGBoost (max_depth=2, hist)
        xgb_t0 = time.time()
        dx_tr = xgb.DMatrix(Xa, label=y[a], base_margin=za)
        dx_va = xgb.DMatrix(Xb, label=y[b], base_margin=zb)
        dx_te = xgb.DMatrix(Xt, base_margin=zt)
        bst_xgb = xgb.train(XGB_PARAMS, dx_tr, num_boost_round=10000,
                            evals=[(dx_va, "val")], early_stopping_rounds=250, verbose_eval=False)
        it_xgb = bst_xgb.best_iteration
        oof_xgb[b] = bst_xgb.predict(dx_va)
        test_xgb += bst_xgb.predict(dx_te) / len(FOLDS)
        auc_xgb_f = roc_auc_score(y[b], oof_xgb[b])
        log(f"  Engine 2 XGBoost  (depth=2):  AUC {auc_xgb_f:.6f} (+{(auc_xgb_f - auc_glm_f)*1e5:.1f} pts, {it_xgb} trees, {time.time() - xgb_t0:.1f}s)")

        # Engine 3: CatBoost (depth=3, oblivious)
        cb_t0 = time.time()
        pool_tr = cb.Pool(Xa, label=y[a], baseline=za)
        pool_va = cb.Pool(Xb, label=y[b], baseline=zb)
        pool_te = cb.Pool(Xt, baseline=zt)
        m_cb = cb.CatBoostClassifier(**CB_PARAMS, early_stopping_rounds=250)
        m_cb.fit(pool_tr, eval_set=pool_va)
        it_cb = m_cb.get_best_iteration()
        oof_cb[b] = m_cb.predict_proba(pool_va)[:, 1]
        test_cb += m_cb.predict_proba(pool_te)[:, 1] / len(FOLDS)
        auc_cb_f = roc_auc_score(y[b], oof_cb[b])
        log(f"  Engine 3 CatBoost (depth=3):  AUC {auc_cb_f:.6f} (+{(auc_cb_f - auc_glm_f)*1e5:.1f} pts, {it_cb} trees, {time.time() - cb_t0:.1f}s)")

        del Ea, Eb, Et, Ga, Gb, Gt, Ga_, Gb_, Gt_, Da, Db, Dt, Xa, Xb, Xt
        del dx_tr, dx_va, dx_te, pool_tr, pool_va, pool_te
        gc.collect()

    # 9. Compute Overall OOF AUC Scores
    auc_glm = roc_auc_score(y, oof_glm)
    auc_lgb = roc_auc_score(y, oof_lgb)
    auc_xgb = roc_auc_score(y, oof_xgb)
    auc_cb = roc_auc_score(y, oof_cb)

    log("\n" + "=" * 80)
    log("🏆 Exp 6 Standalone 5-Fold OOF AUC Results:")
    log(f"  Stage 1 GLM Standalone:        {auc_glm:.6f}")
    log(f"  Engine 1 LightGBM (3 leaves):  {auc_lgb:.6f} (+{(auc_lgb - auc_glm)*1e5:.1f} pts over GLM)")
    log(f"  Engine 2 XGBoost  (depth=2):   {auc_xgb:.6f} (+{(auc_xgb - auc_glm)*1e5:.1f} pts over GLM)")
    log(f"  Engine 3 CatBoost (depth=3):   {auc_cb:.6f} (+{(auc_cb - auc_glm)*1e5:.1f} pts over GLM)")
    log("=" * 80)

    # 10. Pairwise Rank Correlations
    models = {
        "GLM": oof_glm,
        "LGBM": oof_lgb,
        "XGB": oof_xgb,
        "CatBoost": oof_cb
    }
    corr_df = pd.DataFrame(index=models.keys(), columns=models.keys())
    for n1, p1 in models.items():
        for n2, p2 in models.items():
            corr_df.loc[n1, n2] = spearmanr(p1, p2)[0]
    log("\nPairwise Spearman Rank Correlation Matrix:")
    print(corr_df.to_string())

    # 11. Multi-Engine Simplex Ensemble
    r_lgb = rankdata(oof_lgb) / len(oof_lgb)
    r_xgb = rankdata(oof_xgb) / len(oof_xgb)
    r_cb = rankdata(oof_cb) / len(oof_cb)
    r_glm = rankdata(oof_glm) / len(oof_glm)

    best_blend_auc = 0
    best_weights = None
    # Grid search over simplex
    for w_lgb in np.linspace(0.1, 0.6, 6):
        for w_xgb in np.linspace(0.1, 0.6, 6):
            for w_cb in np.linspace(0.1, 0.6, 6):
                w_glm = 1.0 - (w_lgb + w_xgb + w_cb)
                if w_glm < 0:
                    continue
                blend = w_lgb * r_lgb + w_xgb * r_xgb + w_cb * r_cb + w_glm * r_glm
                auc = roc_auc_score(y, blend)
                if auc > best_blend_auc:
                    best_blend_auc = auc
                    best_weights = (w_lgb, w_xgb, w_cb, w_glm)

    w_l, w_x, w_c, w_g = best_weights
    oof_tri_blend = w_l * r_lgb + w_x * r_xgb + w_c * r_cb + w_g * r_glm
    r_test_lgb = rankdata(test_lgb) / len(test_lgb)
    r_test_xgb = rankdata(test_xgb) / len(test_xgb)
    r_test_cb = rankdata(test_cb) / len(test_cb)
    r_test_glm = rankdata(test_glm) / len(test_glm)
    test_tri_blend = w_l * r_test_lgb + w_x * r_test_xgb + w_c * r_test_cb + w_g * r_test_glm

    log(f"\nMulti-Engine Simplex Blend (LGBM={w_l:.2f}, XGB={w_x:.2f}, CB={w_c:.2f}, GLM={w_g:.2f}):")
    log(f"  Raw Simplex OOF AUC: {best_blend_auc:.6f} (+{(best_blend_auc - max(auc_lgb, auc_xgb, auc_cb))*1e5:.1f} pts over best single engine)")

    # 12. Calibration with 5-Zone Zero-Fraud Manifold (ZALL_5)
    def compute_manifold(df):
        clean = ((df["cvv_retry_count"] == 0) & (df["prior_disputes"] == 0) & 
                 (~df["is_new_merchant"].astype(bool)) & (~df["is_foreign_transaction"].astype(bool)) & 
                 (~df["used_vpn"].astype(bool)) & (~df["ip_country_mismatch"].astype(bool)) & 
                 (~df["billing_shipping_mismatch"].astype(bool)) & (~df["is_ai_generated_scam_attempt"].astype(bool))).to_numpy()
        z1 = df["merchant_risk_score"].to_numpy() < 13.1
        z2 = (df["velocity_score"].to_numpy() <= 4.1) & (df["merchant_risk_score"].to_numpy() <= 20.0)
        z34 = clean & (((df["velocity_score"].to_numpy() <= 4.1) & (df["merchant_risk_score"].to_numpy() <= 33.8)) |
                       ((df["velocity_score"].to_numpy() <= 6.0) & (df["merchant_risk_score"].to_numpy() <= 25.0)))
        z5 = clean & (df["velocity_score"].to_numpy() <= 5.0) & (df["merchant_risk_score"].to_numpy() <= 35.0) & (df["amount_usd"].to_numpy() <= 30.0)
        return z1 | z2 | z34 | z5

    m_tr = compute_manifold(tr)
    m_te = compute_manifold(te)

    def calibrate(pred, mask):
        cal = pred.copy()
        fmin = np.min(cal[~mask])
        cal[mask] = np.minimum(cal[mask], fmin - 1e-7)
        return cal

    oof_tri_blend_cal = calibrate(oof_tri_blend, m_tr)
    auc_cal = roc_auc_score(y, oof_tri_blend_cal)
    log(f"  Calibrated Simplex OOF AUC: {auc_cal:.6f} (+{(auc_cal - best_blend_auc)*1e5:.1f} pts manifold gain)")

    # 13. Save Predictions
    np.save(OUT_DIR / "oof_glm.npy", oof_glm)
    np.save(OUT_DIR / "test_glm.npy", test_glm)
    np.save(OUT_DIR / "oof_lgb_shallow.npy", oof_lgb)
    np.save(OUT_DIR / "test_lgb_shallow.npy", test_lgb)
    np.save(OUT_DIR / "oof_xgb_shallow.npy", oof_xgb)
    np.save(OUT_DIR / "test_xgb_shallow.npy", test_xgb)
    np.save(OUT_DIR / "oof_cb_shallow.npy", oof_cb)
    np.save(OUT_DIR / "test_cb_shallow.npy", test_cb)
    np.save(OUT_DIR / "oof_exp6_tri_blend.npy", oof_tri_blend)
    np.save(OUT_DIR / "oof_exp6_tri_blend_cal.npy", oof_tri_blend_cal)
    np.save(OUT_DIR / "test_exp6_tri_blend.npy", test_tri_blend)

    # 14. Sovereign Peak Stack Integration Test
    log("\n" + "=" * 80)
    log("🧪 Sovereign Peak CV Shield Integration Check:")
    shield_path = ROOT_DIR / "oof_preds" / "oof_sovereign_cv95264_shield.npy"
    if shield_path.exists():
        shield_oof = np.load(shield_path)
        shield_auc = roc_auc_score(y, shield_oof)
        log(f"  Current Sovereign Peak Shield CV: {shield_auc:.6f}")

        # Check blend with the calibrated multi-engine shallow booster
        for alpha in [0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15]:
            r_shield = rankdata(shield_oof) / len(shield_oof)
            r_tri = rankdata(oof_tri_blend_cal) / len(oof_tri_blend_cal)
            cand = (1 - alpha) * r_shield + alpha * r_tri
            cand_cal = calibrate(cand, m_tr)
            cand_auc = roc_auc_score(y, cand_cal)
            diff = (cand_auc - shield_auc) * 1e5
            log(f"  Shield + {alpha*100:4.1f}% Exp 6 Tri-Blend: AUC = {cand_auc:.6f} ({diff:+.2f} pts)")
    log("=" * 80)
    log(f"🏁 Exp 6 Completed successfully in {time.time() - T0:.1f}s")

if __name__ == "__main__":
    main()
