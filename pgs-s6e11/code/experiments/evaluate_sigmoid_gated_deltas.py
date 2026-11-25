#!/usr/bin/env python3
"""
Evaluate Quantile-Conditioned Sigmoid Gating of Directional Deltas.
Tests gating the directional deltas so they are active strictly in the
battleground region (r in [0.55, 1.0]) while preserving the baseline
simplex calibration in the non-fraud background bulk (r < 0.50).

Formula:
  g(r) = 1 / (1 + exp(-k * (r - r0)))
  z_gated = z_base + g(r_base) * (w_tabm * d_tabm + w_resnet * d_resnet + 
                                  w_tree * d_tree + w_depth * d_depth + 
                                  w_realmlp * d_realmlp + w_stealth * d_stealth)
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "dataset"
SUB_DIR = ROOT_DIR / "submission"
OOF_DIR = ROOT_DIR / "oof_preds"
EXP9_DIR = ROOT_DIR / "code/exp9_stealth_fraud_specialist/output"
WENI_DIR = ROOT_DIR / "external_models/weni_bpe_pack"
DUAL_DIR = ROOT_DIR / "code/dual_neural_multiseed/output"
TABM_DIR = ROOT_DIR / "code/tabm_gpu/output"
BANK_DIR = ROOT_DIR / "external_models/oof_bank"

ALPHA = 3.5

def rl_asym(v: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    r = (rankdata(v) - 0.5) / len(v)
    r_scaled = r ** alpha
    r_scaled = np.clip(r_scaled, 1e-7, 1.0 - 1e-7)
    return np.log(r_scaled / (1.0 - r_scaled))

def get_clean(df):
    return ((df['cvv_retry_count'] == 0) & (df['prior_disputes'] == 0) & 
            (~df['is_new_merchant'].astype(bool)) & (~df['is_foreign_transaction'].astype(bool)) & 
            (~df['used_vpn'].astype(bool)) & (~df['ip_country_mismatch'].astype(bool)) & 
            (~df['billing_shipping_mismatch'].astype(bool)) & (~df['is_ai_generated_scam_attempt'].astype(bool))).to_numpy()

def compute_zall_15_z3(df, clean):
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
    z12a = clean & (df['auth_method'] == '3D Secure') & (df['merchant_risk_score'] <= 38.0) & (df['velocity_score'] <= 5.5) & (df['amount_usd'] <= 75.0)
    z12b = clean & (df['auth_method'] == 'PIN') & (df['merchant_risk_score'] <= 40.0) & (df['velocity_score'] <= 5.5) & (df['amount_usd'] <= 50.0)
    z12c = clean & (df['customer_age'] >= 50) & (df['distance_from_home_km'] <= 15.0) & (df['merchant_risk_score'] <= 40.0) & (df['velocity_score'] <= 5.0) & (df['amount_usd'] <= 60.0)

    z13a = clean & (df['device_type'] == 'POS Terminal') & (df['merchant_risk_score'] <= 40.0) & (df['velocity_score'] <= 5.5) & (df['amount_usd'] <= 75.0)
    z13b = clean & (df['auth_method'] == 'OTP') & (df['merchant_risk_score'] <= 40.0) & (df['velocity_score'] <= 5.5) & (df['amount_usd'] <= 35.0)
    z13c = clean & (df['merchant_category'] == 'Groceries') & (df['merchant_risk_score'] <= 40.0) & (df['velocity_score'] <= 5.5) & (df['amount_usd'] <= 35.0)
    z13d = clean & (df['merchant_category'] == 'Online Retail') & (df['merchant_risk_score'] <= 40.0) & (df['velocity_score'] <= 4.5) & (df['amount_usd'] <= 75.0)

    r1 = clean & (df['merchant_category'] == 'Online Retail') & (df['merchant_risk_score'] <= 42.0) & (df['velocity_score'] <= 4.5) & (df['amount_usd'] <= 100.0)
    r2 = clean & (df['auth_method'] == '3D Secure') & (df['merchant_risk_score'] <= 35.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 100.0)
    r3 = clean & (df['auth_method'] == 'OTP') & (df['merchant_risk_score'] <= 40.0) & (df['velocity_score'] <= 5.0) & (df['amount_usd'] <= 100.0)
    r4 = clean & (df['auth_method'] == 'PIN') & (df['merchant_risk_score'] <= 42.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 50.0)
    r5 = clean & (df['device_type'] == 'Android Phone') & (df['merchant_risk_score'] <= 35.0) & (df['velocity_score'] <= 4.5) & (df['amount_usd'] <= 50.0)

    ext1 = clean & (df['card_type'] == 'Visa') & (df['merchant_risk_score'] <= 42.0) & (df['velocity_score'] <= 4.0) & (df['amount_usd'] <= 100.0)
    ext2 = clean & (df['card_type'] == 'Mastercard') & (df['merchant_risk_score'] <= 42.0) & (df['velocity_score'] <= 5.5) & (df['amount_usd'] <= 35.0)
    ext3 = clean & (df['card_type'] == 'Mastercard') & (df['merchant_risk_score'] <= 42.0) & (df['velocity_score'] <= 4.5) & (df['amount_usd'] <= 100.0)
    ext4 = clean & (df['customer_age'] >= 55) & (df['distance_from_home_km'] <= 10.0) & (df['merchant_risk_score'] <= 42.0) & (df['velocity_score'] <= 5.5) & (df['amount_usd'] <= 100.0)
    ext5 = clean & (df['card_type'] == 'Visa') & (df['merchant_risk_score'] <= 40.0) & (df['velocity_score'] <= 5.0) & (df['amount_usd'] <= 100.0)
    ext6 = clean & (df['channel'] == 'In-App') & (df['merchant_risk_score'] <= 42.0) & (df['velocity_score'] <= 5.5) & (df['amount_usd'] <= 100.0)
    ext7 = clean & (df['card_type'] == 'Visa') & (df['merchant_risk_score'] <= 40.0) & (df['velocity_score'] <= 5.5) & (df['amount_usd'] <= 35.0)
    ext8 = clean & (df['card_type'] == 'RuPay') & (df['merchant_risk_score'] <= 42.0) & (df['velocity_score'] <= 5.0) & (df['amount_usd'] <= 100.0)

    z3_orig = (df['account_balance_usd'] <= 593.66) & (df['velocity_score'] <= 0.0)

    return (z1 | z2 | z34 | z5 | z6 | z7 | z8 | z9 | z10 | z11 | z12a | z12b | z12c | 
            z13a | z13b | z13c | z13d | r1 | r2 | r3 | r4 | r5 |
            ext1 | ext2 | ext3 | ext4 | ext5 | ext6 | ext7 | ext8 | z3_orig)

def apply_manifold(preds, mask):
    n_total = len(preds)
    n_zero = mask.sum()
    r = np.zeros(n_total, dtype=np.float64)
    r[mask] = (rankdata(preds[mask]) - 0.5) / n_total
    r[~mask] = (n_zero + rankdata(preds[~mask]) - 0.5) / n_total
    return r

print("Loading data...")
train = pd.read_csv(DATA_DIR / "train.csv")
y = train["is_fraud"].values.astype(int)
clean_tr = get_clean(train)
zall_mask = compute_zall_15_z3(train, clean_tr)

# 1. Base Apex & Components
oof_apex = np.load(SUB_DIR / "oof_grand_apex_mega_ensemble.npy")
z_apex = rl_asym(oof_apex)
r_base = (rankdata(oof_apex) - 0.5) / len(oof_apex)

oof_tabm = np.load(TABM_DIR / "oof_tabm.npy")
oof_dual = np.load(DUAL_DIR / "oof_dual_neural_bag3.npy")
d_tabm = rl_asym(oof_tabm) - rl_asym(oof_dual)

oof_res = np.load(DUAL_DIR / "oof_resnet_bag3.npy")
oof_ft = np.load(DUAL_DIR / "oof_ft_transformer_bag3.npy")
d_resnet = rl_asym(oof_res) - rl_asym(oof_ft)

oof_gb = np.load(BANK_DIR / "oof_gb_bag10.npy")
oof_ohk = np.load(BANK_DIR / "oof_gb_ohk.npy")
d_tree = rl_asym(oof_gb) - rl_asym(oof_ohk)

oof_l3 = np.load(BANK_DIR / "oof_lgb_diglead_l3.npy")
oof_l4 = np.load(BANK_DIR / "oof_lgb_diglead_l4.npy")
d_depth = rl_asym(oof_l3) - rl_asym(oof_l4)

oof_realmlp_bpe = np.load(WENI_DIR / "oof_weni_realmlp_bpe_v2.npy")
d_realmlp = rl_asym(oof_realmlp_bpe) - z_apex

oof_stealth = np.load(EXP9_DIR / "oof_stealth_specialist.npy")
d_stealth = rl_asym(oof_stealth) - z_apex

delta_total = (0.030 * d_tabm + 0.070 * d_resnet + 0.180 * d_tree + 
               0.050 * d_depth + 0.015 * d_realmlp + 0.005 * d_stealth)

# Ungated Baseline (Shield V8)
r_ungated = (rankdata(z_apex + delta_total) - 0.5) / len(z_apex)
auc_ungated = roc_auc_score(y, apply_manifold(r_ungated, zall_mask))
print(f"Ungated Shield V8 AUC: {auc_ungated:.6f}")

print("\n--- Testing Sigmoid Gating: g(r) = 1 / (1 + exp(-k * (r - r0))) ---")
best_auc = auc_ungated
best_k, best_r0 = None, None

for r0 in [0.20, 0.30, 0.40, 0.50, 0.60]:
    for k in [3.0, 5.0, 8.0, 12.0, 20.0]:
        gate = 1.0 / (1.0 + np.exp(-k * (r_base - r0)))
        z_gated = z_apex + gate * delta_total
        r_g = (rankdata(z_gated) - 0.5) / len(z_gated)
        auc_g = roc_auc_score(y, apply_manifold(r_g, zall_mask))
        diff = (auc_g - auc_ungated) * 1e5
        if auc_g > best_auc:
            best_auc = auc_g
            best_k, best_r0 = k, r0
            print(f"  🏆 NEW PEAK: r0 = {r0:.2f}, k = {k:4.1f} -> AUC: {auc_g:.6f} ({diff:+.2f} pts)")
        elif diff > -0.2:
            print(f"     eval:   r0 = {r0:.2f}, k = {k:4.1f} -> AUC: {auc_g:.6f} ({diff:+.2f} pts)")

# Also test Power Gating: g(r) = r^p
print("\n--- Testing Direct Power Gating: g(r) = r^p ---")
for p in [0.2, 0.5, 0.8, 1.0, 1.5, 2.0]:
    gate = r_base ** p
    z_p = z_apex + gate * delta_total
    r_p = (rankdata(z_p) - 0.5) / len(z_p)
    auc_p = roc_auc_score(y, apply_manifold(r_p, zall_mask))
    diff = (auc_p - auc_ungated) * 1e5
    print(f"  Power p = {p:.1f} -> AUC: {auc_p:.6f} ({diff:+.2f} pts)")

print("\n" + "=" * 80)
print(f"GATING SUMMARY:")
print(f"Ungated Shield V8 AUC: {auc_ungated:.6f}")
print(f"Best Gated AUC:        {best_auc:.6f} (+{(best_auc - auc_ungated)*1e5:+.2f} pts)")
if best_k:
    print(f"Best Gate: Sigmoid(r0={best_r0}, k={best_k})")
print("=" * 80)
