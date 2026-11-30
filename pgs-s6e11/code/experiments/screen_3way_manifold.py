import itertools, time
import numpy as np
import pandas as pd
from pathlib import Path

ROOT_DIR = Path("pgs-s6e11")
DATA_DIR = ROOT_DIR / "dataset"
EXP_DIR = ROOT_DIR / "code/experiments"

print("Loading train, test, and current ZALL_22 masks...")
tr = pd.read_csv(DATA_DIR / "train.csv")
te = pd.read_csv(DATA_DIR / "test.csv")
y = tr["is_fraud"].to_numpy().astype(bool)

zall22_tr = np.load(EXP_DIR / "zall22_union_train_mask.npy")
zall22_te = np.load(EXP_DIR / "zall22_union_test_mask.npy")
print(f"Current ZALL_22: Train={zall22_tr.sum():,} | Test={zall22_te.sum():,}")

MIN_SUP = 750
FLOOR = 80

ZF = ['cvv_retry_count', 'prior_disputes', 'is_new_merchant', 'is_foreign_transaction',
      'used_vpn', 'ip_country_mismatch', 'billing_shipping_mismatch',
      'is_ai_generated_scam_attempt']
NUM = ['amount_usd', 'hours_since_last_txn', 'txn_count_last_24h', 'distance_from_home_km',
       'card_age_months', 'customer_age', 'account_balance_usd', 'cvv_retry_count',
       'velocity_score', 'time_of_day_hour', 'day_of_week', 'merchant_risk_score', 'prior_disputes']
CATS = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']

preds = []
def add(label, trm, tem):
    preds.append((label, np.asarray(trm, bool), np.asarray(tem, bool)))

for c in NUM:
    vt, vs = tr[c].to_numpy(), te[c].to_numpy()
    for q in (0.02, 0.05, 0.10, 0.20, 0.50):
        t = float(np.quantile(vt, q))
        add(f'{c}<={t:.6g}', vt <= t, vs <= t)
        if q in (0.02, 0.10):
            add(f'{c}>{t:.6g}', vt > t, vs > t)
for c in CATS:
    st, ss = tr[c].astype(str).to_numpy(), te[c].astype(str).to_numpy()
    vals, counts = np.unique(st, return_counts=True)
    for v in vals[counts >= MIN_SUP]:
        add(f'{c}=={v}', st == v, ss == v)
for c in ZF:
    bt, bs = tr[c].astype(bool).to_numpy(), te[c].astype(bool).to_numpy()
    add(f'not {c}', ~bt, ~bs)
    add(c, bt, bs)

names = [p[0] for p in preds]
PTR = np.packbits(np.stack([p[1] for p in preds]), axis=1)
PTE = np.packbits(np.stack([p[2] for p in preds]), axis=1)
PY = np.packbits(y)

print(f"Predicates: {len(names)}. Searching for directed 3-way cell expansions...")
# Find candidate pairs with high support and 1 to 4 frauds
cand_pairs = []
for i in range(len(names)):
    for j in range(i, len(names)):
        m = PTR[i] if i == j else (PTR[i] & PTR[j])
        sup = int(np.bitwise_count(m).sum())
        if sup < 850:
            continue
        frauds = int(np.bitwise_count(m & PY).sum())
        if 1 <= frauds <= 4:
            cand_pairs.append((i, j, m, sup, frauds))

print(f"Candidate near-miss pairs found: {len(cand_pairs):,}")

# For each candidate pair, test 3rd predicate k
extra_hits_tr = np.zeros(PTR.shape[1], np.uint8)
extra_hits_te = np.zeros(PTE.shape[1], np.uint8)
triplets_kept = 0
rules_found = []

for i, j, m_ij, sup_ij, frauds_ij in cand_pairs:
    for k in range(len(names)):
        if k == i or k == j:
            continue
        m_ijk = m_ij & PTR[k]
        sup_ijk = int(np.bitwise_count(m_ijk).sum())
        if sup_ijk < MIN_SUP:
            continue
        if int(np.bitwise_count(m_ijk & PY).sum()) != 0:
            continue
        # Check test rows
        t_ijk = (PTE[i] if i == j else (PTE[i] & PTE[j])) & PTE[k]
        t_arr = np.unpackbits(t_ijk)[:len(te)].astype(bool)
        # Check how many NEW test rows this cell adds beyond ZALL_22
        new_test_rows = int((t_arr & ~zall22_te).sum())
        if new_test_rows < FLOOR:
            continue
        extra_hits_tr |= m_ijk
        extra_hits_te |= t_ijk
        triplets_kept += 1
        if len(rules_found) < 10:
            rules_found.append(f"{names[i]} & {names[j]} & {names[k]} (+{new_test_rows} test rows)")

extra_tr = np.unpackbits(extra_hits_tr)[:len(tr)].astype(bool) & ~zall22_tr
extra_te = np.unpackbits(extra_hits_te)[:len(te)].astype(bool) & ~zall22_te

print(f"--- 3-Way Triplet Screening Results ---")
print(f"Triplets kept: {triplets_kept}")
print(f"New Pure Train Rows Added: {int(extra_tr.sum()):,} (Frauds in added rows: {int(y[extra_tr].sum())})")
print(f"New Test Rows Added       : {int(extra_te.sum()):,}")
for r in rules_found:
    print("  Rule:", r)

if extra_te.sum() > 0:
    zall23_tr = zall22_tr | extra_tr
    zall23_te = zall22_te | extra_te
    print(f"New ZALL_23 Total: Train={zall23_tr.sum():,} ({zall23_tr.mean():.2%}) | Test={zall23_te.sum():,} ({zall23_te.mean():.2%})")
    np.save(EXP_DIR / "zall23_train_mask.npy", zall23_tr)
    np.save(EXP_DIR / "zall23_test_mask.npy", zall23_te)
    print("Saved zall23 masks!")
else:
    print("ZALL_22 already captures all significant high-support zero-fraud cells at MIN_SUP=750.")
