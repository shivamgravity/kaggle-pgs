#!/usr/bin/env python3
"""
Continuous 8-Dimensional Directional Engine Optimizer.
Uses Nelder-Mead / Powell optimization directly on 5-Fold Stratified OOF ROC-AUC
to find the optimal combination of 8 architectural vectors:
  1. w_tabm     : TabM 16-Head Batch-Ensemble GPU Delta
  2. w_resnet   : PyTorch Tabular ResNet Entity-Embedding Delta
  3. w_tree     : 10-Bag GBDT Tree Diversity Delta
  4. w_depth    : Shallow Tree L3 Regularization Delta
  5. w_realmlp  : RealMLP BPE V2 Tokenized Neural Delta
  6. w_stealth  : Exp 9 Stealth Fraud Specialist (Focal Loss) Delta
  7. w_pseudo   : Exp 12 Semi-Supervised Pseudo Booster Delta
  8. w_v3       : RealMLP GPU V3 First-Party Delta

Evaluated under asymmetric rare-event power scaling (alpha = 3.5)
combined with the verified ZALL_15+Z3 zero-fraud manifold.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "dataset"
SUB_DIR = ROOT_DIR / "submission"
OOF_DIR = ROOT_DIR / "oof_preds"
EXP9_DIR = ROOT_DIR / "code/exp9_stealth_fraud_specialist/output"
EXP12_DIR = ROOT_DIR / "code/experiments/exp12_output"
WENI_DIR = ROOT_DIR / "external_models/weni_bpe_pack"
DUAL_DIR = ROOT_DIR / "code/dual_neural_multiseed/output"
TABM_DIR = ROOT_DIR / "code/tabm_gpu/output"
BANK_DIR = ROOT_DIR / "external_models/oof_bank"
REALMLP_DIR = ROOT_DIR / "code/realmlp_gpu_v3/output"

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

print("Loading dataset and OOF files...")
train = pd.read_csv(DATA_DIR / "train.csv")
y = train["is_fraud"].values.astype(int)
clean_tr = get_clean(train)
zall_mask = compute_zall_15_z3(train, clean_tr)

# 1. Base Apex
oof_apex = np.load(SUB_DIR / "oof_grand_apex_mega_ensemble.npy")
z_apex = rl_asym(oof_apex)

# 2. 8 Architectural Vectors
oof_tabm = np.load(TABM_DIR / "oof_tabm.npy")
oof_dual = np.load(DUAL_DIR / "oof_dual_neural_bag3.npy")
d1_tabm = rl_asym(oof_tabm) - rl_asym(oof_dual)

oof_res = np.load(DUAL_DIR / "oof_resnet_bag3.npy")
oof_ft = np.load(DUAL_DIR / "oof_ft_transformer_bag3.npy")
d2_resnet = rl_asym(oof_res) - rl_asym(oof_ft)

oof_gb = np.load(BANK_DIR / "oof_gb_bag10.npy")
oof_ohk = np.load(BANK_DIR / "oof_gb_ohk.npy")
d3_tree = rl_asym(oof_gb) - rl_asym(oof_ohk)

oof_l3 = np.load(BANK_DIR / "oof_lgb_diglead_l3.npy")
oof_l4 = np.load(BANK_DIR / "oof_lgb_diglead_l4.npy")
d4_depth = rl_asym(oof_l3) - rl_asym(oof_l4)

oof_realmlp_bpe = np.load(WENI_DIR / "oof_weni_realmlp_bpe_v2.npy")
d5_realmlp = rl_asym(oof_realmlp_bpe) - z_apex

oof_stealth = np.load(EXP9_DIR / "oof_stealth_specialist.npy")
d6_stealth = rl_asym(oof_stealth) - z_apex

oof_pseudo = np.load(EXP12_DIR / "oof_pseudo_lgb.npy")
d7_pseudo = rl_asym(oof_pseudo) - z_apex

oof_v3 = np.load(REALMLP_DIR / "oof_realmlp_v3.npy")
d8_v3 = rl_asym(oof_v3) - z_apex

deltas = [d1_tabm, d2_resnet, d3_tree, d4_depth, d5_realmlp, d6_stealth, d7_pseudo, d8_v3]

# Baseline weights: [w_tabm, w_resnet, w_tree, w_depth, w_realmlp, w_stealth, w_pseudo, w_v3]
w0 = np.array([0.030, 0.070, 0.180, 0.050, 0.015, 0.005, 0.000, 0.000])

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def evaluate_weights(weights):
    z = z_apex.copy()
    for w, d in zip(weights, deltas):
        if abs(w) > 1e-5:
            z += w * d
    r = (rankdata(z) - 0.5) / len(z)
    r_cal = apply_manifold(r, zall_mask)
    return roc_auc_score(y, r_cal)

auc_init = evaluate_weights(w0)
print(f"\nInitial Shield V8 AUC: {auc_init:.6f}")

# Multi-start Nelder-Mead with early stopping
best_auc = auc_init
best_weights = w0.copy()

print("\nStarting Nelder-Mead Optimization on 5-Fold Stratified OOF...")
iteration = [0]

def objective(w):
    iteration[0] += 1
    # Penalize extreme weights
    reg = 0.01 * np.sum(np.maximum(0, np.abs(w) - 0.35)**2)
    auc = evaluate_weights(w)
    score = -(auc - reg)
    if auc > best_auc:
        print(f"  [Iter {iteration[0]:3d}] 🏆 New Peak AUC: {auc:.6f} (+{(auc - auc_init)*1e5:+.2f} pts) | Weights: {np.round(w, 4).tolist()}")
    return score

# Run Nelder-Mead
res = minimize(
    objective,
    w0,
    method='Nelder-Mead',
    options={'maxiter': 120, 'xatol': 1e-3, 'fatol': 1e-6, 'disp': True}
)

best_w = res.x
final_auc = evaluate_weights(best_w)

# Fold-by-fold evaluation of best weights
z_opt = z_apex.copy()
for w, d in zip(best_w, deltas):
    z_opt += w * d
r_opt = (rankdata(z_opt) - 0.5) / len(z_opt)
r_opt_cal = apply_manifold(r_opt, zall_mask)

fold_aucs = [roc_auc_score(y[va], r_opt_cal[va]) for _, va in skf.split(train, y)]

print("\n" + "=" * 80)
print("OPTIMIZATION RESULTS:")
print(f"Initial Pooled AUC (Shield V8): {auc_init:.6f}")
print(f"Optimal Pooled AUC:             {final_auc:.6f} (+{(final_auc - auc_init)*1e5:+.2f} pts)")
print(f"Mean Fold AUC:                  {np.mean(fold_aucs):.6f} (+/- {np.std(fold_aucs):.6f})")
print("Fold Breakdown:")
for f, a in enumerate(fold_aucs):
    print(f"  Fold {f}: {a:.6f}")
print(f"Optimal Weights: {np.round(best_w, 4).tolist()}")
print("=" * 80)
