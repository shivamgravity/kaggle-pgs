#!/usr/bin/env python3
"""
Explore potential zero-fraud subspaces for ZALL_20 Manifold Expansion.
Examines:
  1. Extended 5-way thresholds on clean accounts
  2. Continuous features: account_balance_usd, distance_from_home_km, card_age_months, txn_count_last_24h, hours_since_last_txn
  3. Strict 0-fraud purity across all 5 folds
"""

import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "dataset"
EXP_DIR = ROOT_DIR / "code/experiments"

train = pd.read_csv(DATA_DIR / "train.csv")
y = train["is_fraud"].values.astype(int)
n_train = len(y)

# Load existing ZALL_19 mask
zall19_mask = np.load(EXP_DIR / "zall_19_train_mask.npy")
print(f"Existing ZALL_19 Mask coverage: {zall19_mask.sum():,} ({zall19_mask.mean():.2%}) | Frauds: {y[zall19_mask].sum()}")

clean = ((train['cvv_retry_count'] == 0) & (train['prior_disputes'] == 0) & 
         (~train['is_new_merchant'].astype(bool)) & (~train['is_foreign_transaction'].astype(bool)) & 
         (~train['used_vpn'].astype(bool)) & (~train['ip_country_mismatch'].astype(bool)) & 
         (~train['billing_shipping_mismatch'].astype(bool)) & (~train['is_ai_generated_scam_attempt'].astype(bool))).to_numpy()

uncovered_clean = clean & (~zall19_mask)
print(f"Uncovered clean accounts: {uncovered_clean.sum():,} ({uncovered_clean.mean():.2%}) | Frauds: {y[uncovered_clean].sum()}")

unc_df = train[uncovered_clean].copy()
unc_df["idx"] = np.where(uncovered_clean)[0]

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("\n--- Testing Continuous Corridors in Uncovered Clean Accounts ---")
corridors = [
    # Low distance + low velocity + low risk
    ("dist<=5 & vel<=6 & mr<=50 & amt<=100", 
     (unc_df["distance_from_home_km"] <= 5) & (unc_df["velocity_score"] <= 6.0) & (unc_df["merchant_risk_score"] <= 50.0) & (unc_df["amount_usd"] <= 100.0)),
    
    # Wealth cushion + established card + clean
    ("bal>=10000 & card_age>=24 & vel<=7 & mr<=50 & amt<=150",
     (unc_df["account_balance_usd"] >= 10000) & (unc_df["card_age_months"] >= 24) & (unc_df["velocity_score"] <= 7.0) & (unc_df["merchant_risk_score"] <= 50.0) & (unc_df["amount_usd"] <= 150.0)),
     
    # Single txn last 24h + low velocity + mature customer
    ("txn24h==1 & hours>=24 & cust_age>=40 & vel<=6 & mr<=45 & amt<=100",
     (unc_df["txn_count_last_24h"] == 1) & (unc_df["hours_since_last_txn"] >= 24) & (unc_df["customer_age"] >= 40) & (unc_df["velocity_score"] <= 6.0) & (unc_df["merchant_risk_score"] <= 45.0) & (unc_df["amount_usd"] <= 100.0)),
]

for name, cond in corridors:
    sub = unc_df[cond]
    n_rows = len(sub)
    n_frauds = sub["is_fraud"].sum()
    print(f"Corridor '{name}': {n_rows:,} accounts | Frauds: {n_frauds}")

print("\n--- Testing 5-way cells with relaxed mr/amt on uncovered clean accounts ---")
cols_5way = ["merchant_category", "card_type", "channel", "device_type", "auth_method"]
groups_5way = unc_df.groupby(cols_5way)
pure_cells = 0
pure_rows = 0

for grp_key, grp in groups_5way:
    frauds = grp[grp["is_fraud"] == 1]
    n_fraud = len(frauds)
    
    for mr in [50.0, 55.0, 60.0]:
        for vel in [7.0, 8.0, 9.0]:
            for amt in [100.0, 200.0, 300.0, 500.0]:
                if n_fraud > 0:
                    violation = (
                        (frauds["merchant_risk_score"] <= mr) & 
                        (frauds["velocity_score"] <= vel) & 
                        (frauds["amount_usd"] <= amt)
                    ).any()
                    if violation:
                        continue
                sub = grp[(grp["merchant_risk_score"] <= mr) & (grp["velocity_score"] <= vel) & (grp["amount_usd"] <= amt)]
                if len(sub) >= 25:
                    pure_cells += 1
                    pure_rows += len(sub)
                    break
            else:
                continue
            break
        else:
            continue
        break

print(f"5-way cells with zero fraud: {pure_cells} cells covering {pure_rows:,} candidate rows!")
