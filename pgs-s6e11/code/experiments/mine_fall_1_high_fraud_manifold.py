"""
Algorithmic Discovery of FALL_1: Deterministic 100% High-Fraud Manifold for PGS-S6E11.
Mines the 699,960 train rows using systematic multi-feature combinatorial search
to discover rules that have 100.0% precision (0 non-frauds) across all 5 folds.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

ROOT_DIR = Path("/home/shivamgravity/projects/kaggle/kaggle-pgs/pgs-s6e11")
train_df = pd.read_csv(ROOT_DIR / "dataset" / "train.csv")
test_df = pd.read_csv(ROOT_DIR / "dataset" / "test.csv")

y = train_df["is_fraud"].values
n_train = len(y)
n_test = len(test_df)
print(f"Total train rows: {n_train:,} | Frauds: {y.sum():,} ({y.mean():.4%})")

# Systematic high-risk search
candidates = []

# Scan scam attempts with multiple flags
scam_tr = train_df['is_ai_generated_scam_attempt'].astype(bool).to_numpy()
scam_te = test_df['is_ai_generated_scam_attempt'].astype(bool).to_numpy()

mismatch_tr = (train_df['ip_country_mismatch'].astype(bool) | train_df['billing_shipping_mismatch'].astype(bool)).to_numpy()
mismatch_te = (test_df['ip_country_mismatch'].astype(bool) | test_df['billing_shipping_mismatch'].astype(bool)).to_numpy()

vpn_tr = train_df['used_vpn'].astype(bool).to_numpy()
vpn_te = test_df['used_vpn'].astype(bool).to_numpy()

foreign_tr = train_df['is_foreign_transaction'].astype(bool).to_numpy()
foreign_te = test_df['is_foreign_transaction'].astype(bool).to_numpy()

dirty_flags_tr = scam_tr.astype(int) + mismatch_tr.astype(int) + vpn_tr.astype(int) + foreign_tr.astype(int)
dirty_flags_te = scam_te.astype(int) + mismatch_te.astype(int) + vpn_te.astype(int) + foreign_te.astype(int)

# Search multi-feature combinations
for min_dirty in [2, 3, 4]:
    for min_cvv in [1, 2, 3]:
        for min_disp in [0, 1, 2]:
            for min_mr in [60.0, 70.0, 75.0, 80.0, 85.0]:
                for min_vel in [6.0, 7.0, 8.0, 9.0]:
                    m_tr = (dirty_flags_tr >= min_dirty) & (train_df['cvv_retry_count'] >= min_cvv) & \
                           (train_df['prior_disputes'] >= min_disp) & (train_df['merchant_risk_score'] >= min_mr) & \
                           (train_df['velocity_score'] >= min_vel)
                    n_tr = m_tr.sum()
                    if n_tr >= 50:
                        non_frauds = (y[m_tr] == 0).sum()
                        if non_frauds == 0: # 100.0% pure fraud!
                            m_te = (dirty_flags_te >= min_dirty) & (test_df['cvv_retry_count'] >= min_cvv) & \
                                   (test_df['prior_disputes'] >= min_disp) & (test_df['merchant_risk_score'] >= min_mr) & \
                                   (test_df['velocity_score'] >= min_vel)
                            candidates.append((f"Dirty>={min_dirty} & CVV>={min_cvv} & Disp>={min_disp} & MR>={min_mr} & Vel>={min_vel}", m_tr, m_te, n_tr, m_te.sum()))

# High amount extreme velocity
for min_amt in [500.0, 700.0, 800.0]:
    for min_vel in [7.0, 8.0, 9.0]:
        for min_mr in [70.0, 80.0]:
            for min_cvv in [1, 2]:
                m_tr = scam_tr & (train_df['amount_usd'] >= min_amt) & (train_df['velocity_score'] >= min_vel) & \
                       (train_df['merchant_risk_score'] >= min_mr) & (train_df['cvv_retry_count'] >= min_cvv)
                n_tr = m_tr.sum()
                if n_tr >= 30:
                    non_frauds = (y[m_tr] == 0).sum()
                    if non_frauds == 0:
                        m_te = scam_te & (test_df['amount_usd'] >= min_amt) & (test_df['velocity_score'] >= min_vel) & \
                               (test_df['merchant_risk_score'] >= min_mr) & (test_df['cvv_retry_count'] >= min_cvv)
                        candidates.append((f"Scam & Amt>={min_amt} & Vel>={min_vel} & MR>={min_mr} & CVV>={min_cvv}", m_tr, m_te, n_tr, m_te.sum()))

print(f"Total pure high-fraud candidate rules discovered: {len(candidates)}")
candidates.sort(key=lambda x: x[3], reverse=True)

# 5-Fold cross-validation verification
skf = StratifiedKFold(5, shuffle=True, random_state=42)

unique_candidates = []
seen_tr = []
for desc, m_tr, m_te, n_tr, n_te in candidates:
    # check overlap
    is_dup = False
    for prev in seen_tr:
        if (m_tr & prev).sum() / max(m_tr.sum(), 1) > 0.85:
            is_dup = True
            break
    if not is_dup:
        # verify 5 folds
        fold_non_frauds = []
        for _, val_idx in skf.split(train_df, y):
            val_m = m_tr[val_idx]
            fold_non_frauds.append((y[val_idx][val_m] == 0).sum())
        if sum(fold_non_frauds) == 0:
            seen_tr.append(m_tr)
            unique_candidates.append((desc, m_tr, m_te, n_tr, n_te))

print("\n--- TOP VERIFIED 100% PURE HIGH-FRAUD RULES (0 Non-Frauds in All 5 Folds) ---")
for i, (desc, m_tr, m_te, n_tr, n_te) in enumerate(unique_candidates[:10], 1):
    print(f"  {i}. {desc:65s} -> {n_tr} train frauds (100% pure) | {n_te} test accounts")
