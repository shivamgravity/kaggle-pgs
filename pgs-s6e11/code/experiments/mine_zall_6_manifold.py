"""
Algorithmic Discovery of Zone 6 Zero-Fraud Deterministic Manifold (ZALL_6).
Mines the remaining 658,659 train rows (outside ZALL_5) to find strictly pure (0 fraud)
sub-manifolds with >= 500 rows in train and corresponding coverage in test.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

ROOT_DIR = Path("/home/shivamgravity/projects/kaggle/kaggle-pgs/pgs-s6e11")
train_df = pd.read_csv(ROOT_DIR / "dataset" / "train.csv")
test_df = pd.read_csv(ROOT_DIR / "dataset" / "test.csv")

y = train_df["is_fraud"].values
n_train = len(y)
n_test = len(test_df)

# Base Clean Flag
clean_tr = ((train_df['cvv_retry_count'] == 0) & (train_df['prior_disputes'] == 0) & 
            (~train_df['is_new_merchant'].astype(bool)) & (~train_df['is_foreign_transaction'].astype(bool)) & 
            (~train_df['used_vpn'].astype(bool)) & (~train_df['ip_country_mismatch'].astype(bool)) & 
            (~train_df['billing_shipping_mismatch'].astype(bool)) & (~train_df['is_ai_generated_scam_attempt'].astype(bool))).to_numpy()

clean_te = ((test_df['cvv_retry_count'] == 0) & (test_df['prior_disputes'] == 0) & 
            (~test_df['is_new_merchant'].astype(bool)) & (~test_df['is_foreign_transaction'].astype(bool)) & 
            (~test_df['used_vpn'].astype(bool)) & (~test_df['ip_country_mismatch'].astype(bool)) & 
            (~test_df['billing_shipping_mismatch'].astype(bool)) & (~test_df['is_ai_generated_scam_attempt'].astype(bool))).to_numpy()

# Existing 5 Zones
z1_tr = train_df['merchant_risk_score'].to_numpy() < 13.1
z2_tr = (train_df['velocity_score'].to_numpy() <= 4.1) & (train_df['merchant_risk_score'].to_numpy() <= 20.0)
z34_tr = clean_tr & (((train_df['velocity_score'].to_numpy() <= 4.1) & (train_df['merchant_risk_score'].to_numpy() <= 33.8)) |
                     ((train_df['velocity_score'].to_numpy() <= 6.0) & (train_df['merchant_risk_score'].to_numpy() <= 25.0)))
z5_tr = clean_tr & (train_df['velocity_score'].to_numpy() <= 5.0) & (train_df['merchant_risk_score'].to_numpy() <= 35.0) & (train_df['amount_usd'].to_numpy() <= 30.0)

zall_5_tr = z1_tr | z2_tr | z34_tr | z5_tr

print(f"Current ZALL_5: {zall_5_tr.sum():,} train rows ({zall_5_tr.mean():.2%}) | Frauds: {y[zall_5_tr].sum()}")
search_mask = ~zall_5_tr
print(f"Remaining search space: {search_mask.sum():,} train rows with {y[search_mask].sum():,} frauds\n")

# Features to explore
candidates = []

# 1. Clean transactions with low txn_count_last_24h, moderate MR, and low Amount
for mr in [28.0, 30.0, 32.0, 35.0, 38.0, 40.0]:
    for amt in [15.0, 20.0, 25.0, 30.0, 40.0]:
        for vel in [4.0, 5.0, 6.0, 7.0]:
            for txn_cnt in [1, 2]:
                m_tr = search_mask & clean_tr & (train_df['velocity_score'] <= vel) & (train_df['merchant_risk_score'] <= mr) & (train_df['amount_usd'] <= amt) & (train_df['txn_count_last_24h'] <= txn_cnt)
                n_tr = m_tr.sum()
                if n_tr >= 400 and y[m_tr].sum() == 0:
                    candidates.append((f"Clean & Vel<={vel} & MR<={mr} & Amt<={amt} & TxnCnt<={txn_cnt}", m_tr, n_tr))

# 2. Local transactions (Distance < X) + Clean + Low Amount
for dist in [5.0, 10.0, 15.0, 20.0]:
    for amt in [15.0, 20.0, 25.0, 30.0]:
        for mr in [25.0, 30.0, 35.0]:
            m_tr = search_mask & clean_tr & (train_df['distance_from_home_km'] <= dist) & (train_df['amount_usd'] <= amt) & (train_df['merchant_risk_score'] <= mr)
            n_tr = m_tr.sum()
            if n_tr >= 400 and y[m_tr].sum() == 0:
                candidates.append((f"Clean & Dist<={dist}km & Amt<={amt} & MR<={mr}", m_tr, n_tr))

# 3. High Account Balance + Clean + Low MR
for bal in [5000.0, 8000.0, 10000.0, 15000.0]:
    for mr in [20.0, 25.0, 28.0, 30.0]:
        for vel in [4.0, 5.0, 6.0]:
            m_tr = search_mask & clean_tr & (train_df['account_balance_usd'] >= bal) & (train_df['merchant_risk_score'] <= mr) & (train_df['velocity_score'] <= vel)
            n_tr = m_tr.sum()
            if n_tr >= 400 and y[m_tr].sum() == 0:
                candidates.append((f"Clean & Bal>={bal} & MR<={mr} & Vel<={vel}", m_tr, n_tr))

# 4. Long Card Age + Clean + Low MR
for cage in [24, 36, 48, 60]:
    for mr in [25.0, 30.0, 33.0]:
        for amt in [25.0, 30.0, 40.0]:
            m_tr = search_mask & clean_tr & (train_df['card_age_months'] >= cage) & (train_df['merchant_risk_score'] <= mr) & (train_df['amount_usd'] <= amt)
            n_tr = m_tr.sum()
            if n_tr >= 400 and y[m_tr].sum() == 0:
                candidates.append((f"Clean & CardAge>={cage}m & MR<={mr} & Amt<={amt}", m_tr, n_tr))

# 5. Decision Tree partition mining on search space
num_cols = ['velocity_score', 'merchant_risk_score', 'amount_usd', 'customer_age', 'account_balance_usd', 
            'hours_since_last_txn', 'distance_from_home_km', 'card_age_months', 'txn_count_last_24h']
X_s = train_df.loc[search_mask, num_cols].fillna(0).values
y_s = y[search_mask]
for depth in [5, 6, 7]:
    dt = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=500, random_state=42)
    dt.fit(X_s, y_s)
    leaves = dt.apply(X_s)
    for leaf in np.unique(leaves):
        l_mask = (leaves == leaf)
        if y_s[l_mask].sum() == 0 and l_mask.sum() >= 400:
            full_mask = np.zeros(n_train, dtype=bool)
            full_mask[search_mask] = l_mask
            candidates.append((f"DT(depth={depth}, leaf={leaf})", full_mask, l_mask.sum()))

print(f"Total pure candidate rules discovered: {len(candidates)}")
# Deduplicate and sort by sample size
candidates.sort(key=lambda x: x[2], reverse=True)

seen_masks = []
unique_candidates = []
for desc, mask, n in candidates:
    # check overlap
    is_duplicate = False
    for prev_mask in seen_masks:
        overlap = (mask & prev_mask).sum() / max(mask.sum(), 1)
        if overlap > 0.90:
            is_duplicate = True
            break
    if not is_duplicate:
        seen_masks.append(mask)
        unique_candidates.append((desc, mask, n))

print("\n--- TOP UNIQUE CANDIDATE ZERO-FRAUD RULES (0 Frauds in Train) ---")
for i, (desc, mask, n) in enumerate(unique_candidates[:12], 1):
    print(f"  {i}. {desc:60s} -> {n:,} rows ({n/n_train:.2%}) | 0 frauds")
