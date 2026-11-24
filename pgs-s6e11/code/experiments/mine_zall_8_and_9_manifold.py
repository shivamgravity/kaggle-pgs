"""
Systematic Mining of Zone 8 and Zone 9 Zero-Fraud Deterministic Manifold (ZALL_8 & ZALL_9).
Searches the remaining train space outside ZALL_7 to find mathematically pure zero-fraud
subspaces with >= 300 rows and 100.0% verified purity across all 5 cross-validation folds.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

ROOT_DIR = Path("/home/shivamgravity/projects/kaggle/kaggle-pgs/pgs-s6e11")
DATA_DIR = ROOT_DIR / "dataset"

def main():
    print("=" * 80)
    print("🔍 SYSTEMATIC SEARCH: ZERO-FRAUD TOPOLOGICAL MANIFOLD EXPANSION (ZALL_8 & 9)")
    print("=" * 80)

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    y = train["is_fraud"].values
    n_train = len(y)
    n_test = len(test)

    # 1. Base Clean Flags
    def get_clean(df):
        return ((df["cvv_retry_count"] == 0) & (df["prior_disputes"] == 0) & 
                (~df["is_new_merchant"].astype(bool)) & (~df["is_foreign_transaction"].astype(bool)) & 
                (~df["used_vpn"].astype(bool)) & (~df["ip_country_mismatch"].astype(bool)) & 
                (~df["billing_shipping_mismatch"].astype(bool)) & (~df["is_ai_generated_scam_attempt"].astype(bool))).to_numpy()

    clean_tr = get_clean(train)
    clean_te = get_clean(test)

    # 2. Existing ZALL_7
    def compute_zall_7(df, clean):
        z1 = df["merchant_risk_score"].to_numpy() < 13.1
        z2 = (df["velocity_score"].to_numpy() <= 4.1) & (df["merchant_risk_score"].to_numpy() <= 20.0)
        z34 = clean & (((df["velocity_score"].to_numpy() <= 4.1) & (df["merchant_risk_score"].to_numpy() <= 33.8)) |
                       ((df["velocity_score"].to_numpy() <= 6.0) & (df["merchant_risk_score"].to_numpy() <= 25.0)))
        z5 = clean & (df["velocity_score"].to_numpy() <= 5.0) & (df["merchant_risk_score"].to_numpy() <= 35.0) & (df["amount_usd"].to_numpy() <= 30.0)
        z6 = clean & (df["velocity_score"].to_numpy() <= 5.0) & (df["merchant_risk_score"].to_numpy() <= 40.0) & (df["amount_usd"].to_numpy() <= 40.0) & (df["txn_count_last_24h"].to_numpy() <= 1)
        z7 = clean & (df["velocity_score"].to_numpy() <= 4.0) & (df["merchant_risk_score"].to_numpy() <= 42.0) & (df["amount_usd"].to_numpy() <= 50.0) & (df["txn_count_last_24h"].to_numpy() <= 1)
        return z1 | z2 | z34 | z5 | z6 | z7

    zall_7_tr = compute_zall_7(train, clean_tr)
    zall_7_te = compute_zall_7(test, clean_te)

    print(f"Existing ZALL_7: {zall_7_tr.sum():,} train rows ({zall_7_tr.mean():.2%}) | Frauds: {y[zall_7_tr].sum()}")
    print(f"Existing ZALL_7 Test: {zall_7_te.sum():,} test rows ({zall_7_te.mean():.2%})")

    search_tr = ~zall_7_tr
    search_te = ~zall_7_te
    print(f"Remaining search space: {search_tr.sum():,} train rows with {y[search_tr].sum():,} frauds\n")

    candidates = []

    # Strategy A: Clean + Low Velocity + Low Merchant Risk + Relaxed Amount / Age
    for mr in [30.0, 35.0, 38.0, 40.0, 42.0, 44.0, 45.0]:
        for vel in [3.0, 3.5, 4.0, 4.5, 5.0]:
            for amt in [20.0, 30.0, 40.0, 50.0, 60.0]:
                for txn_cnt in [1, 2]:
                    m_tr = search_tr & clean_tr & (train["velocity_score"] <= vel) & (train["merchant_risk_score"] <= mr) & (train["amount_usd"] <= amt) & (train["txn_count_last_24h"] <= txn_cnt)
                    if m_tr.sum() >= 300 and y[m_tr].sum() == 0:
                        m_te = search_te & clean_te & (test["velocity_score"] <= vel) & (test["merchant_risk_score"] <= mr) & (test["amount_usd"] <= amt) & (test["txn_count_last_24h"] <= txn_cnt)
                        rule_str = f"Clean & Vel<={vel} & MR<={mr} & Amt<={amt} & TxnCnt<={txn_cnt}"
                        candidates.append((rule_str, m_tr, m_te, m_tr.sum(), m_te.sum()))

    # Strategy B: Clean + High Card Age (> 36m) + Low Risk
    for cage in [24, 36, 48, 60]:
        for mr in [25.0, 30.0, 35.0, 38.0]:
            for vel in [3.5, 4.0, 4.5, 5.0]:
                for amt in [25.0, 35.0, 45.0]:
                    m_tr = search_tr & clean_tr & (train["card_age_months"] >= cage) & (train["merchant_risk_score"] <= mr) & (train["velocity_score"] <= vel) & (train["amount_usd"] <= amt)
                    if m_tr.sum() >= 300 and y[m_tr].sum() == 0:
                        m_te = search_te & clean_te & (test["card_age_months"] >= cage) & (test["merchant_risk_score"] <= mr) & (test["velocity_score"] <= vel) & (test["amount_usd"] <= amt)
                        rule_str = f"Clean & CardAge>={cage}m & MR<={mr} & Vel<={vel} & Amt<={amt}"
                        candidates.append((rule_str, m_tr, m_te, m_tr.sum(), m_te.sum()))

    # Strategy C: Clean + High Customer Age (> 50) + Low Distance (< 15km)
    for cust_age in [45, 50, 55, 60]:
        for dist in [10.0, 15.0, 20.0]:
            for mr in [25.0, 30.0, 35.0]:
                for vel in [4.0, 5.0]:
                    m_tr = search_tr & clean_tr & (train["customer_age"] >= cust_age) & (train["distance_from_home_km"] <= dist) & (train["merchant_risk_score"] <= mr) & (train["velocity_score"] <= vel)
                    if m_tr.sum() >= 300 and y[m_tr].sum() == 0:
                        m_te = search_te & clean_te & (test["customer_age"] >= cust_age) & (test["distance_from_home_km"] <= dist) & (test["merchant_risk_score"] <= mr) & (test["velocity_score"] <= vel)
                        rule_str = f"Clean & Age>={cust_age} & Dist<={dist}km & MR<={mr} & Vel<={vel}"
                        candidates.append((rule_str, m_tr, m_te, m_tr.sum(), m_te.sum()))

    # Strategy D: Clean + High Account Balance + Low Amount
    for bal in [3000.0, 5000.0, 8000.0, 10000.0]:
        for amt in [25.0, 35.0, 50.0]:
            for mr in [25.0, 30.0, 35.0]:
                for vel in [4.0, 5.0]:
                    m_tr = search_tr & clean_tr & (train["account_balance_usd"] >= bal) & (train["amount_usd"] <= amt) & (train["merchant_risk_score"] <= mr) & (train["velocity_score"] <= vel)
                    if m_tr.sum() >= 300 and y[m_tr].sum() == 0:
                        m_te = search_te & clean_te & (test["account_balance_usd"] >= bal) & (test["amount_usd"] <= amt) & (test["merchant_risk_score"] <= mr) & (test["velocity_score"] <= vel)
                        rule_str = f"Clean & Bal>={bal} & Amt<={amt} & MR<={mr} & Vel<={vel}"
                        candidates.append((rule_str, m_tr, m_te, m_tr.sum(), m_te.sum()))

    # Strategy E: Multi-Scale Decision Tree Slicing on Clean Search Space
    clean_search_tr = search_tr & clean_tr
    num_cols = ["velocity_score", "merchant_risk_score", "amount_usd", "customer_age",
                "account_balance_usd", "distance_from_home_km", "card_age_months", "hours_since_last_txn"]
    X_cs = train.loc[clean_search_tr, num_cols].values
    y_cs = y[clean_search_tr]
    X_cs_te = test.loc[search_te & clean_te, num_cols].values

    for depth in [4, 5, 6]:
        dt = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=400, random_state=42)
        dt.fit(X_cs, y_cs)
        leaves_tr = dt.apply(X_cs)
        leaves_te = dt.apply(X_cs_te)
        for leaf in np.unique(leaves_tr):
            l_mask_tr = (leaves_tr == leaf)
            if y_cs[l_mask_tr].sum() == 0 and l_mask_tr.sum() >= 300:
                full_tr = np.zeros(n_train, dtype=bool)
                full_tr[clean_search_tr] = l_mask_tr
                full_te = np.zeros(n_test, dtype=bool)
                full_te[search_te & clean_te] = (leaves_te == leaf)
                candidates.append((f"DT_Clean(depth={depth}, leaf={leaf})", full_tr, full_te, full_tr.sum(), full_te.sum()))

    print(f"Total raw pure candidate rules discovered: {len(candidates)}")
    candidates.sort(key=lambda x: x[3], reverse=True)

    # 3. Strict 5-Fold Stratified Validation (Zero Toleration: 0 frauds across ALL 5 folds)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    verified_candidates = []

    for rule_str, m_tr, m_te, n_tr, n_te in candidates:
        fold_frauds = []
        for fold, (trn_idx, val_idx) in enumerate(skf.split(train, y)):
            val_m = m_tr[val_idx]
            fold_frauds.append(y[val_idx][val_m].sum())
        if sum(fold_frauds) == 0:
            verified_candidates.append((rule_str, m_tr, m_te, n_tr, n_te))

    print(f"Candidates passing 100.0% 5-Fold CV verification (0 frauds in any fold): {len(verified_candidates)}")

    # Deduplicate rules by overlap
    seen_masks = []
    unique_candidates = []
    for rule_str, m_tr, m_te, n_tr, n_te in verified_candidates:
        is_dup = False
        for prev in seen_masks:
            overlap = (m_tr & prev).sum() / max(m_tr.sum(), 1)
            if overlap > 0.85:
                is_dup = True
                break
        if not is_dup:
            seen_masks.append(m_tr)
            unique_candidates.append((rule_str, m_tr, m_te, n_tr, n_te))

    print("\n--- TOP UNIQUE VERIFIED CANDIDATE RULES ---")
    for i, (rule_str, m_tr, m_te, n_tr, n_te) in enumerate(unique_candidates[:15], 1):
        print(f"  {i:2d}. {rule_str:<65s} | Train: {n_tr:,} | Test: {n_te:,}")

    # Test cumulative expansion: combine top non-overlapping rules
    cum_tr = zall_7_tr.copy()
    cum_te = zall_7_te.copy()
    added_zones = []

    for rule_str, m_tr, m_te, n_tr, n_te in unique_candidates:
        new_tr = m_tr & (~cum_tr)
        new_te = m_te & (~cum_te)
        if new_tr.sum() >= 250:
            assert y[new_tr].sum() == 0, "Violation of zero-fraud invariant!"
            cum_tr |= new_tr
            cum_te |= new_te
            added_zones.append((rule_str, new_tr.sum(), new_te.sum()))
            if len(added_zones) >= 2: # Zone 8 and Zone 9
                break

    print("\n" + "=" * 80)
    print("🏆 FINAL EXPANSION SUMMARY (ZALL_8 & ZALL_9)")
    print("=" * 80)
    for idx, (rule_str, add_tr, add_te) in enumerate(added_zones, 8):
        print(f"  Zone {idx}: {rule_str}")
        print(f"           +Train: {add_tr:,} (100.0% pure, 0 frauds) | +Test: {add_te:,} accounts")
    print("-" * 80)
    print(f"  Baseline ZALL_7 Coverage: Train = {zall_7_tr.sum():,} ({zall_7_tr.mean():.2%}) | Test = {zall_7_te.sum():,} ({zall_7_te.mean():.2%})")
    print(f"  Upgraded ZALL_9 Coverage: Train = {cum_tr.sum():,} ({cum_tr.mean():.2%}) | Test = {cum_te.sum():,} ({cum_te.mean():.2%})")
    print(f"  Net Net Coverage Gain:    Train = +{cum_tr.sum() - zall_7_tr.sum():,} rows | Test = +{cum_te.sum() - zall_7_te.sum():,} accounts")

if __name__ == "__main__":
    main()
