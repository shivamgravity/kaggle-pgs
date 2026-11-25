"""
================================================================================
Experiment 14: Battleground Residual Specialist Booster (5-Fold Stratified CV)
================================================================================
Frontiers Targeted:
  1. Battleground Sample Weight Focusing (w=3.5 for r in [0.70, 0.985])
  2. Contextual Anomaly Ratios (Amount / Group Mean, Velocity / Card Age, Risk Compound)
  3. Margin Offset Boosting: init_score = logit(U(Shield_V6))
  4. Proper Margin Addition: final_z = z_base + raw_margin
================================================================================
"""

import time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.special import logit, expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "dataset"
SUB_DIR = ROOT_DIR / "submission"
OOF_DIR = ROOT_DIR / "oof_preds"
OUT_DIR = ROOT_DIR / "code" / "experiments" / "exp14_output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

U = lambda v: (rankdata(v) - 0.5) / len(v)
L = lambda v: logit(np.clip(U(v), 1e-7, 1.0 - 1e-7))

def main():
    print("=" * 80)
    print("🚀 TRAINING EXP 14: BATTLEGROUND RESIDUAL SPECIALIST BOOSTER")
    print("=" * 80)

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    y_train = train["is_fraud"].values.astype(int)
    n_train = len(train)
    n_test = len(test)

    # 1. Load Sovereign Shield V10 as Margin Anchor
    oof_shield = np.load(OOF_DIR / "oof_sovereign_cv952800_shield_v10.npy")
    test_shield = pd.read_csv(SUB_DIR / "sovereign_cv952800_shield_v10_submission.csv")["is_fraud"].values

    base_auc = roc_auc_score(y_train, oof_shield)
    print(f"Base Sovereign Shield V10 OOF AUC: {base_auc:.6f}")

    r_tr_shield = U(oof_shield)
    r_te_shield = U(test_shield)

    bg_mask_tr = (r_tr_shield >= 0.70) & (r_tr_shield < 0.985)
    base_bg_auc = roc_auc_score(y_train[bg_mask_tr], oof_shield[bg_mask_tr])
    print(f"Battleground Train Rows: {bg_mask_tr.sum():,} ({bg_mask_tr.mean():.2%}) | Frauds: {y_train[bg_mask_tr].sum():,}")
    print(f"Base Shield AUC inside Battleground: {base_bg_auc:.6f}")

    # Margin Offsets
    z_tr = L(oof_shield)
    z_te = L(test_shield)

    # 2. Engineer Contextual Anomaly Ratios
    print("\n--- Engineering Contextual Anomaly Ratios & Interactions ---")
    for df in [train, test]:
        # Anomaly Ratios
        df["velocity_to_card_age"] = df["velocity_score"] / (df["card_age_months"] + 1.0)
        df["velocity_to_txn_count"] = df["velocity_score"] / (df["txn_count_last_24h"] + 1.0)
        df["amount_to_balance"] = df["amount_usd"] / (df["account_balance_usd"] + 10.0)
        df["mr_to_vel"] = df["merchant_risk_score"] / (df["velocity_score"] + 1.0)
        df["mr_x_vel"] = df["merchant_risk_score"] * df["velocity_score"]
        df["risk_compound"] = df["merchant_risk_score"] * df["velocity_score"] * (df["cvv_retry_count"] + 1)
        df["dist_to_age"] = df["distance_from_home_km"] / (df["customer_age"] + 1.0)
        df["hours_x_vel"] = df["hours_since_last_txn"] * df["velocity_score"]

        # Non-Monotonic Indicators
        df["mr_danger_peak"] = ((df["merchant_risk_score"] >= 65) & (df["merchant_risk_score"] <= 80)).astype(int)
        df["mr_extreme_drop"] = (df["merchant_risk_score"] > 80).astype(int)
        df["vel_danger_peak"] = ((df["velocity_score"] >= 45) & (df["velocity_score"] <= 55)).astype(int)

        # Multi-Way Keys
        df["cat_channel"] = df["merchant_category"] + "__" + df["channel"]
        df["cat_auth"] = df["merchant_category"] + "__" + df["auth_method"]

    # Category Group Means for Contextual Deviation
    cat_means = train.groupby("merchant_category")["amount_usd"].agg(["mean", "std"]).reset_index()
    cat_means.columns = ["merchant_category", "cat_amt_mean", "cat_amt_std"]
    train = train.merge(cat_means, on="merchant_category", how="left")
    test = test.merge(cat_means, on="merchant_category", how="left")

    for df in [train, test]:
        df["amount_cat_diff"] = df["amount_usd"] - df["cat_amt_mean"]
        df["amount_cat_ratio"] = df["amount_usd"] / (df["cat_amt_mean"] + 1e-5)
        df["amount_cat_zscore"] = df["amount_cat_diff"] / (df["cat_amt_std"] + 1e-5)

    BASE_NUMS = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
                 "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
                 "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes"]
    FLAGS = ["is_foreign_transaction", "is_new_merchant", "used_vpn",
             "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
    CATS = ["merchant_category", "card_type", "auth_method", "channel", "device_type", "cat_channel", "cat_auth"]
    NEW_FEATS = ["velocity_to_card_age", "velocity_to_txn_count", "amount_to_balance", "mr_to_vel",
                 "mr_x_vel", "risk_compound", "dist_to_age", "hours_x_vel", "mr_danger_peak",
                 "mr_extreme_drop", "vel_danger_peak", "amount_cat_diff", "amount_cat_ratio", "amount_cat_zscore"]

    for col in CATS:
        train[col] = train[col].astype("category")
        test[col] = test[col].astype("category")

    FEATS = BASE_NUMS + FLAGS + CATS + NEW_FEATS
    print(f"Total Features: {len(FEATS)}")

    # Battleground Sample Weights: 3.5x on Battleground Rows
    sample_weights_all = np.ones(n_train, dtype=np.float32)
    sample_weights_all[bg_mask_tr] = 3.5

    params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "num_leaves": 8,
        "max_depth": 4,
        "learning_rate": 0.03,
        "subsample": 0.85,
        "colsample_bytree": 0.8,
        "min_child_samples": 50,
        "random_state": 42,
        "verbose": -1,
        "n_estimators": 800
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(n_train, dtype=np.float64)
    oof_delta = np.zeros(n_train, dtype=np.float64)
    test_preds = np.zeros(n_test, dtype=np.float64)
    test_delta = np.zeros(n_test, dtype=np.float64)

    print("\n--- Training 5-Fold Battleground Residual Specialist ---")
    t0 = time.time()
    for fold, (trn_idx, val_idx) in enumerate(skf.split(train, y_train)):
        t_fold = time.time()
        X_tr = train.iloc[trn_idx][FEATS]
        y_tr = y_train[trn_idx]
        w_tr = sample_weights_all[trn_idx]
        z_tr_fold = z_tr[trn_idx]

        X_va = train.iloc[val_idx][FEATS]
        y_va = y_train[val_idx]
        z_va_fold = z_tr[val_idx]

        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_tr, y_tr,
            sample_weight=w_tr,
            init_score=z_tr_fold,
            eval_set=[(X_va, y_va)],
            eval_init_score=[z_va_fold],
            callbacks=[lgb.early_stopping(50, verbose=False)]
        )

        delta_va = model.predict(X_va, raw_score=True)
        p_val = expit(z_va_fold + delta_va)
        oof_preds[val_idx] = p_val
        oof_delta[val_idx] = delta_va

        delta_te = model.predict(test[FEATS], raw_score=True)
        test_delta += delta_te / 5.0
        test_preds += expit(z_te + delta_te) / 5.0

        auc_fold = roc_auc_score(y_va, p_val)
        bg_fold = bg_mask_tr[val_idx]
        auc_bg_fold = roc_auc_score(y_va[bg_fold], p_val[bg_fold])
        auc_base_fold = roc_auc_score(y_va, oof_shield[val_idx])
        print(f"Fold {fold}: Total AUC = {auc_fold:.6f} (vs Base {auc_base_fold:.6f}) | Battleground AUC = {auc_bg_fold:.6f} [{time.time()-t_fold:.1f}s]", flush=True)

    tot_auc = roc_auc_score(y_train, oof_preds)
    tot_bg_auc = roc_auc_score(y_train[bg_mask_tr], oof_preds[bg_mask_tr])
    print(f"\n🏆 Residual Model Total AUC: {tot_auc:.6f} (Lift vs Shield V10: {(tot_auc - base_auc)*1e5:+.2f} pts)")
    print(f"🏆 Battleground AUC:         {tot_bg_auc:.6f} (Lift inside BG: {(tot_bg_auc - base_bg_auc)*1e5:+.2f} pts)")

    # Test Rank Fusion with Delta
    print("\n--- Evaluating Fusion of Raw Delta with Sovereign Shield V10 ---")
    r_delta = U(oof_delta)
    for w in [0.005, 0.01, 0.02, 0.03, 0.05, 0.10]:
        cand_blend = (1.0 - w) * r_tr_shield + w * r_delta
        auc_blend = roc_auc_score(y_train, cand_blend)
        lift = (auc_blend - base_auc) * 1e5
        print(f"Shield V10 + {w*100:4.1f}% Delta: AUC = {auc_blend:.6f} (Lift: {lift:+.2f} pts)")

    # Save outputs
    np.save(OUT_DIR / "oof_exp14_battleground_specialist.npy", oof_preds)
    np.save(OUT_DIR / "oof_exp14_specialist_delta.npy", oof_delta)
    np.save(OUT_DIR / "test_exp14_battleground_specialist.npy", test_preds)
    np.save(OUT_DIR / "test_exp14_specialist_delta.npy", test_delta)
    print(f"\n✅ Saved OOF to: {OUT_DIR / 'oof_exp14_battleground_specialist.npy'}")
    print(f"✅ Saved Test to: {OUT_DIR / 'test_exp14_battleground_specialist.npy'}")

if __name__ == "__main__":
    main()
