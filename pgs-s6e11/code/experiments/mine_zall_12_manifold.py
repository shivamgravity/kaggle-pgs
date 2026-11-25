"""
================================================================================
Systematic Mining of Zero-Fraud Manifold Zone 12 (ZALL_12 Exploration)
================================================================================
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "dataset"

def main():
    print("=" * 80)
    print("🔍 SYSTEMATIC SEARCH: ZERO-FRAUD MANIFOLD EXPANSION (ZALL_12)")
    print("=" * 80)

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    y = train["is_fraud"].values
    n_train = len(y)
    n_test = len(test)

    def get_clean(df):
        return ((df["cvv_retry_count"] == 0) & (df["prior_disputes"] == 0) & 
                (~df["is_new_merchant"].astype(bool)) & (~df["is_foreign_transaction"].astype(bool)) & 
                (~df["used_vpn"].astype(bool)) & (~df["ip_country_mismatch"].astype(bool)) & 
                (~df["billing_shipping_mismatch"].astype(bool)) & (~df["is_ai_generated_scam_attempt"].astype(bool))).to_numpy()

    clean_tr = get_clean(train)
    clean_te = get_clean(test)

    def compute_zall_11(df, clean):
        z1 = df['merchant_risk_score'].to_numpy() < 13.1
        z2 = (df['velocity_score'].to_numpy() <= 4.1) & (df['merchant_risk_score'].to_numpy() <= 20.0)
        z34 = clean & (((df['velocity_score'].to_numpy() <= 4.1) & (df['merchant_risk_score'].to_numpy() <= 33.8)) |
                       ((df['velocity_score'].to_numpy() <= 6.0) & (df['merchant_risk_score'].to_numpy() <= 25.0)))
        z5 = clean & (df['velocity_score'].to_numpy() <= 5.0) & (df['merchant_risk_score'].to_numpy() <= 35.0) & (df['amount_usd'].to_numpy() <= 30.0)
        z6 = clean & (df['velocity_score'].to_numpy() <= 5.0) & (df['merchant_risk_score'].to_numpy() <= 40.0) & (df['amount_usd'].to_numpy() <= 40.0) & (df['txn_count_last_24h'].to_numpy() <= 1)
        z7 = clean & (df['velocity_score'].to_numpy() <= 4.0) & (df['merchant_risk_score'].to_numpy() <= 42.0) & (df['amount_usd'].to_numpy() <= 50.0) & (df['txn_count_last_24h'].to_numpy() <= 1)
        z8 = clean & (df['card_age_months'] >= 48) & (df['merchant_risk_score'] <= 38.0) & (df['velocity_score'] <= 5.0) & (df['amount_usd'] <= 45.0)
        z9 = clean & (df['velocity_score'] <= 5.0) & (df['merchant_risk_score'] <= 40.0) & (df['amount_usd'] <= 60.0) & (df['txn_count_last_24h'] <= 1)
        card_opened_age = df['customer_age'].to_numpy() - (df['card_age_months'].to_numpy() / 12.0)
        z10 = clean & (card_opened_age < 18.0) & (df['merchant_risk_score'].to_numpy() <= 35.0) & (df['velocity_score'].to_numpy() <= 7.0)
        z11 = clean & (df['distance_from_home_km'].to_numpy() <= 10.0) & (df['merchant_risk_score'].to_numpy() <= 38.0) & (df['velocity_score'].to_numpy() <= 4.0) & (df['amount_usd'].to_numpy() <= 50.0)
        return z1 | z2 | z34 | z5 | z6 | z7 | z8 | z9 | z10 | z11

    zall_11_tr = compute_zall_11(train, clean_tr)
    zall_11_te = compute_zall_11(test, clean_te)

    print(f"Existing ZALL_11 Train: {zall_11_tr.sum():,} rows ({zall_11_tr.mean():.2%}) | Frauds: {y[zall_11_tr].sum()}")
    print(f"Existing ZALL_11 Test : {zall_11_te.sum():,} rows ({zall_11_te.mean():.2%})")

    search_tr = ~zall_11_tr & clean_tr
    search_te = ~zall_11_te & clean_te
    print(f"Search space (Clean & outside ZALL_11): {search_tr.sum():,} train rows | {y[search_tr].sum():,} frauds\n")

    candidates = []

    # Strategy 1: Auth Method / Channel / Category specific zero-fraud zones
    for cat_col in ["auth_method", "channel", "merchant_category", "device_type"]:
        for val in train[cat_col].unique():
            for mr in [30.0, 35.0, 38.0, 40.0]:
                for vel in [3.5, 4.5, 5.5]:
                    for amt in [35.0, 50.0, 75.0]:
                        m_tr = search_tr & (train[cat_col] == val) & (train["merchant_risk_score"] <= mr) & (train["velocity_score"] <= vel) & (train["amount_usd"] <= amt)
                        if m_tr.sum() >= 250 and y[m_tr].sum() == 0:
                            m_te = search_te & (test[cat_col] == val) & (test["merchant_risk_score"] <= mr) & (test["velocity_score"] <= vel) & (test["amount_usd"] <= amt)
                            rule = f"{cat_col}=='{val}' & MR<={mr} & Vel<={vel} & Amt<={amt}"
                            candidates.append((rule, m_tr, m_te, m_tr.sum(), m_te.sum()))

    # Strategy 2: High Account Balance & Low Velocity
    for bal in [2000.0, 4000.0, 6000.0, 8000.0]:
        for mr in [35.0, 38.0, 40.0, 42.0]:
            for vel in [4.0, 5.0]:
                for amt in [40.0, 60.0, 80.0]:
                    m_tr = search_tr & (train["account_balance_usd"] >= bal) & (train["merchant_risk_score"] <= mr) & (train["velocity_score"] <= vel) & (train["amount_usd"] <= amt)
                    if m_tr.sum() >= 250 and y[m_tr].sum() == 0:
                        m_te = search_te & (test["account_balance_usd"] >= bal) & (test["merchant_risk_score"] <= mr) & (test["velocity_score"] <= vel) & (test["amount_usd"] <= amt)
                        rule = f"Bal>={bal} & MR<={mr} & Vel<={vel} & Amt<={amt}"
                        candidates.append((rule, m_tr, m_te, m_tr.sum(), m_te.sum()))

    # Strategy 3: Older cardholders (> 55) & local (< 20km)
    for age in [50, 55, 60]:
        for dist in [15.0, 25.0]:
            for mr in [35.0, 40.0]:
                for vel in [4.0, 5.0]:
                    for amt in [40.0, 60.0]:
                        m_tr = search_tr & (train["customer_age"] >= age) & (train["distance_from_home_km"] <= dist) & (train["merchant_risk_score"] <= mr) & (train["velocity_score"] <= vel) & (train["amount_usd"] <= amt)
                        if m_tr.sum() >= 250 and y[m_tr].sum() == 0:
                            m_te = search_te & (test["customer_age"] >= age) & (test["distance_from_home_km"] <= dist) & (test["merchant_risk_score"] <= mr) & (test["velocity_score"] <= vel) & (test["amount_usd"] <= amt)
                            rule = f"CustAge>={age} & Dist<={dist}km & MR<={mr} & Vel<={vel} & Amt<={amt}"
                            candidates.append((rule, m_tr, m_te, m_tr.sum(), m_te.sum()))

    # Strategy 4: Transaction hours (business hours daytime 9am - 5pm)
    for mr in [35.0, 40.0]:
        for vel in [4.0, 5.0]:
            for amt in [40.0, 60.0]:
                m_tr = search_tr & (train["time_of_day_hour"] >= 9) & (train["time_of_day_hour"] <= 17) & (train["merchant_risk_score"] <= mr) & (train["velocity_score"] <= vel) & (train["amount_usd"] <= amt) & (train["txn_count_last_24h"] <= 1)
                if m_tr.sum() >= 250 and y[m_tr].sum() == 0:
                    m_te = search_te & (test["time_of_day_hour"] >= 9) & (test["time_of_day_hour"] <= 17) & (test["merchant_risk_score"] <= mr) & (test["velocity_score"] <= vel) & (test["amount_usd"] <= amt) & (test["txn_count_last_24h"] <= 1)
                    rule = f"Hour 9-17 & TxnCnt<=1 & MR<={mr} & Vel<={vel} & Amt<={amt}"
                    candidates.append((rule, m_tr, m_te, m_tr.sum(), m_te.sum()))

    print(f"Total candidate zero-fraud subspaces found: {len(candidates)}")

    # Sort candidates by test volume
    candidates.sort(key=lambda x: x[4], reverse=True)

    print("\n--- Top 10 Candidate Manifold Expansions ---")
    for i, (rule, m_tr, m_te, n_tr, n_te) in enumerate(candidates[:15]):
        print(f"#{i+1:2d}: {rule:<65} | Train: {n_tr:4d} rows (0 fraud) | Test: {n_te:4d} rows")

    # Evaluate CV impact on Sovereign Shield V5
    shield_v5 = np.load(ROOT_DIR / "oof_preds" / "oof_sovereign_cv952653_shield.npy")
    base_auc = roc_auc_score(y, shield_v5)
    print(f"\nBaseline Sovereign Shield V5 AUC: {base_auc:.6f}")

    if candidates:
        best_rule, best_tr, best_te, best_n_tr, best_n_te = candidates[0]
        new_zall_tr = zall_11_tr | best_tr
        shield_cal = shield_v5.copy()
        # Rank preserving calibration
        n_total = len(shield_cal)
        n_zero = new_zall_tr.sum()
        r_cal = np.zeros(n_total, dtype=np.float64)
        from scipy.stats import rankdata
        r_cal[new_zall_tr] = (rankdata(shield_cal[new_zall_tr]) - 0.5) / n_total
        r_cal[~new_zall_tr] = (n_zero + rankdata(shield_cal[~new_zall_tr]) - 0.5) / n_total
        auc_cal = roc_auc_score(y, r_cal)
        print(f"ZALL_12 (Adding #{1}: {best_rule}):")
        print(f"  New Coverage: Train={new_zall_tr.sum():,} ({new_zall_tr.mean():.2%}), Test adds {best_n_te} accounts")
        print(f"  Calibrated OOF AUC: {auc_cal:.6f} (Lift: {(auc_cal - base_auc)*1e5:+.2f} pts)")

if __name__ == "__main__":
    main()
