import glob, itertools, os, time, json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
from pathlib import Path
import sys

ROOT_DIR = Path("pgs-s6e11")
DATA_DIR = ROOT_DIR / "dataset"
EXP_DIR = ROOT_DIR / "code/experiments"
SUB_DIR = ROOT_DIR / "submission"

sys.path.append(str(EXP_DIR))
sys.path.append(str(ROOT_DIR / "code/hybrid_blend"))
from generate_cv953469_shield_v25 import get_clean, compute_zall_21_z3

print("Loading train and test...")
tr = pd.read_csv(DATA_DIR / "train.csv")
te = pd.read_csv(DATA_DIR / "test.csv")
y = tr["is_fraud"].to_numpy().astype(bool)

ZF = ['cvv_retry_count', 'prior_disputes', 'is_new_merchant', 'is_foreign_transaction',
      'used_vpn', 'ip_country_mismatch', 'billing_shipping_mismatch',
      'is_ai_generated_scam_attempt']

def zones(f):
    r = f.merchant_risk_score.to_numpy()
    v = f.velocity_score.to_numpy()
    clean_a = ((f.cvv_retry_count == 0) & (f.prior_disputes == 0)
               & ~f.is_new_merchant.astype(bool).to_numpy()
               & ~f.is_foreign_transaction.astype(bool).to_numpy()
               & ~f.used_vpn.astype(bool).to_numpy()
               & ~f.ip_country_mismatch.astype(bool).to_numpy()
               & ~f.billing_shipping_mismatch.astype(bool).to_numpy()
               & ~f.is_ai_generated_scam_attempt.astype(bool).to_numpy())
    z_a = ((r < 13.1) | ((v <= 4.1) & (r <= 20.0)) | (clean_a & (v <= 4.1) & (r <= 33.8))
           | ((v <= 6.0) & (r <= 25.0) & ~f.is_new_merchant.astype(bool).to_numpy()))
    clean_b = (f[ZF] == 0).all(axis=1).to_numpy()
    z_b = (((r < 13.1) | ((v <= 4.1) & (r <= 21.5)) | ((v <= 5.8) & (r <= 20.1))
            | ((v <= 10.0) & (r <= 13.6)))
           | (clean_b & (((v <= 4.1) & (r <= 34.6)) | ((v <= 6.0) & (r <= 25.3))
                         | ((v <= 10.0) & (r <= 16.8)))))
    return z_a, z_b

ztr_a, ztr_b = zones(tr)
zte_a, zte_b = zones(te)

MIN_SUP = 750
FLOOR = 100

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

pair_hits_te = np.zeros(PTE.shape[1], np.uint8)
pair_hits_tr = np.zeros(PTR.shape[1], np.uint8)
kept = 0
for i, j in itertools.combinations_with_replacement(range(len(names)), 2):
    m = PTR[i] if i == j else (PTR[i] & PTR[j])
    sup = int(np.bitwise_count(m).sum())
    if sup < MIN_SUP:
        continue
    if int(np.bitwise_count(m & PY).sum()) != 0:
        continue
    t = PTE[i] if i == j else (PTE[i] & PTE[j])
    if int(np.unpackbits(t)[:len(te)].astype(bool).sum()) < FLOOR:
        continue
    pair_hits_te |= t
    pair_hits_tr |= m
    kept += 1

cells_te = np.unpackbits(pair_hits_te)[:len(te)].astype(bool) & ~(zte_a | zte_b)
cells_tr = np.unpackbits(pair_hits_tr)[:len(tr)].astype(bool) & ~(ztr_a | ztr_b)

ahmed_mask_tr = (ztr_a | ztr_b) | cells_tr
ahmed_mask_te = (zte_a | zte_b) | cells_te

zall21_tr = np.load(EXP_DIR / "zall_21_train_mask.npy")
clean_te = get_clean(te)
zall21_te = compute_zall_21_z3(te, clean_te)

union_tr = zall21_tr | ahmed_mask_tr
union_te = zall21_te | ahmed_mask_te

print(f"--- Manifold Statistics ---")
print(f"ZALL_21: Train={zall21_tr.sum():,} ({zall21_tr.mean():.2%}), Frauds={y[zall21_tr].sum()} | Test={zall21_te.sum():,} ({zall21_te.mean():.2%})")
print(f"Ahmed  : Train={ahmed_mask_tr.sum():,} ({ahmed_mask_tr.mean():.2%}), Frauds={y[ahmed_mask_tr].sum()} | Test={ahmed_mask_te.sum():,} ({ahmed_mask_te.mean():.2%})")
print(f"Union  : Train={union_tr.sum():,} ({union_tr.mean():.2%}), Frauds={y[union_tr].sum()} | Test={union_te.sum():,} ({union_te.mean():.2%})")

# Save precomputed masks
np.save(EXP_DIR / "ahmed_train_mask.npy", ahmed_mask_tr)
np.save(EXP_DIR / "ahmed_test_mask.npy", ahmed_mask_te)
np.save(EXP_DIR / "zall22_union_train_mask.npy", union_tr)
np.save(EXP_DIR / "zall22_union_test_mask.npy", union_te)
print("Saved precomputed masks to disk successfully!")
