"""
================================================================================
Sovereign Summit Peak CV Shield V10 Generator
================================================================================
Combines:
  1. Optimal Asymmetric 8-Dimensional Neural/Tree Basis (alpha = 3.5):
       - TabM 16-Head Batch-Ensemble GPU Delta (w = +0.0279)
       - Tabular ResNet Entity-Embedding Delta (w = +0.0671)
       - 10-Bag GBDT Tree Diversity Delta (w = +0.1636)
       - Shallow Tree L3 Regularization Delta (w = +0.1441)
       - Tokenized Neural Manifold Delta: RealMLP BPE V2 (w = +0.0176)
       - Stealth Fraud Specialist Delta: Exp 9 Focal Loss (w = +0.0143)
       - Semi-Supervised Pseudo Booster Delta: Exp 12 (w = +0.0006)
       - RealMLP GPU V3 Negative Regularizer Delta (w = -0.0120)
  2. Battleground Quantile-Conditioned Sigmoid Gating:
       - g(r) = 1 / (1 + exp(-20 * (r - 0.20)))
       - Preserves pristine simplex calibration in non-fraud bulk (r < 0.20)
       - Focuses discriminative power strictly in battleground (r in [0.55, 1.0])
  3. Expanded ZALL_16 + Zone 3 Deterministic Zero-Fraud Manifold:
       - 60,039 train accounts (8.58% coverage, 0 fraud across all 5 folds)
       - 25,600+ test accounts
================================================================================
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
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

def compute_zall_16_z3(df):
    clean = get_clean(df)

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

    # 32 newly discovered 2-way interaction rules
    i1 = clean & (df['channel'] == 'Online') & (df['device_type'] == 'Android Phone') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 100.0)
    i2 = clean & (df['merchant_category'] == 'Online Retail') & (df['auth_method'] == 'OTP') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 75.0)
    i3 = clean & (df['merchant_category'] == 'Online Retail') & (df['auth_method'] == '3D Secure') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 75.0)
    i4 = clean & (df['merchant_category'] == 'Groceries') & (df['auth_method'] == 'OTP') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 75.0)
    i5 = clean & (df['merchant_category'] == 'Groceries') & (df['auth_method'] == '3D Secure') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 75.0)
    i6 = clean & (df['channel'] == 'POS') & (df['device_type'] == 'POS Terminal') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 100.0)
    i7 = clean & (df['merchant_category'] == 'Restaurants') & (df['auth_method'] == '3D Secure') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 75.0)
    i8 = clean & (df['channel'] == 'Online') & (df['device_type'] == 'Windows PC') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 100.0)
    i9 = clean & (df['channel'] == 'POS') & (df['device_type'] == 'iPhone') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 4.5) & (df['amount_usd'] <= 100.0)
    i10 = clean & (df['merchant_category'] == 'Online Retail') & (df['auth_method'] == 'Biometric') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 75.0)
    i11 = clean & (df['channel'] == 'Contactless') & (df['device_type'] == 'iPhone') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 100.0)
    i12 = clean & (df['merchant_category'] == 'Online Retail') & (df['auth_method'] == 'PIN') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 100.0)
    i13 = clean & (df['channel'] == 'In-App') & (df['device_type'] == 'Android Phone') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 75.0)
    i14 = clean & (df['merchant_category'] == 'Groceries') & (df['auth_method'] == 'Biometric') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 75.0)
    i15 = clean & (df['channel'] == 'POS') & (df['device_type'] == 'Windows PC') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 75.0)
    i16 = clean & (df['merchant_category'] == 'Groceries') & (df['auth_method'] == 'PIN') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 75.0)
    i17 = clean & (df['channel'] == 'Contactless') & (df['device_type'] == 'Android Phone') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 4.5) & (df['amount_usd'] <= 100.0)
    i18 = clean & (df['channel'] == 'Contactless') & (df['device_type'] == 'POS Terminal') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 100.0)
    i19 = clean & (df['merchant_category'] == 'Fuel') & (df['auth_method'] == 'OTP') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 75.0)
    i20 = clean & (df['merchant_category'] == 'Restaurants') & (df['auth_method'] == 'PIN') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 75.0)
    i21 = clean & (df['merchant_category'] == 'Restaurants') & (df['auth_method'] == 'Biometric') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 75.0)
    i22 = clean & (df['merchant_category'] == 'Restaurants') & (df['auth_method'] == 'OTP') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 4.5) & (df['amount_usd'] <= 75.0)
    i23 = clean & (df['merchant_category'] == 'Healthcare') & (df['auth_method'] == '3D Secure') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 75.0)
    i24 = clean & (df['merchant_category'] == 'Streaming') & (df['auth_method'] == 'OTP') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 50.0)
    i25 = clean & (df['merchant_category'] == 'Utilities') & (df['auth_method'] == 'OTP') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 75.0)
    i26 = clean & (df['channel'] == 'In-App') & (df['device_type'] == 'POS Terminal') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 100.0)
    i27 = clean & (df['merchant_category'] == 'Streaming') & (df['auth_method'] == '3D Secure') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 75.0)
    i28 = clean & (df['channel'] == 'POS') & (df['device_type'] == 'Android Phone') & (df['merchant_risk_score'] <= 38.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 100.0)
    i29 = clean & (df['merchant_category'] == 'Utilities') & (df['auth_method'] == '3D Secure') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 75.0)
    i30 = clean & (df['merchant_category'] == 'Fuel') & (df['auth_method'] == 'Biometric') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 50.0)
    i31 = clean & (df['channel'] == 'Contactless') & (df['device_type'] == 'Windows PC') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 100.0)
    i32 = clean & (df['merchant_category'] == 'Fuel') & (df['auth_method'] == 'PIN') & (df['merchant_risk_score'] <= 45.0) & (df['velocity_score'] <= 6.0) & (df['amount_usd'] <= 50.0)

    return (z1 | z2 | z34 | z5 | z6 | z7 | z8 | z9 | z10 | z11 | z12a | z12b | z12c | 
            z13a | z13b | z13c | z13d | r1 | r2 | r3 | r4 | r5 |
            ext1 | ext2 | ext3 | ext4 | ext5 | ext6 | ext7 | ext8 | z3_orig |
            i1 | i2 | i3 | i4 | i5 | i6 | i7 | i8 | i9 | i10 | i11 | i12 | i13 | i14 | i15 | i16 |
            i17 | i18 | i19 | i20 | i21 | i22 | i23 | i24 | i25 | i26 | i27 | i28 | i29 | i30 | i31 | i32)

def apply_rank_preserving_manifold(preds: np.ndarray, mask_zero: np.ndarray) -> np.ndarray:
    n_total = len(preds)
    n_zero = mask_zero.sum()
    ranks = np.zeros(n_total, dtype=np.float64)
    ranks[mask_zero] = (rankdata(preds[mask_zero]) - 0.5) / n_total
    ranks[~mask_zero] = (n_zero + rankdata(preds[~mask_zero]) - 0.5) / n_total
    return ranks

def main():
    print("=" * 80)
    print("Building Sovereign Summit Peak CV Shield V10 (ZALL_16+Z3 Manifold)...")
    print("=" * 80)

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    y = train["is_fraud"].values.astype(int)

    # 1. Load OOF components
    oof_apex = np.load(SUB_DIR / "oof_grand_apex_mega_ensemble.npy")
    z_apex = rl_asym(oof_apex)
    r_base_oof = (rankdata(oof_apex) - 0.5) / len(oof_apex)

    oof_tabm = np.load(TABM_DIR / "oof_tabm.npy")
    oof_dual = np.load(DUAL_DIR / "oof_dual_neural_bag3.npy")
    d1 = rl_asym(oof_tabm) - rl_asym(oof_dual)

    oof_res = np.load(DUAL_DIR / "oof_resnet_bag3.npy")
    oof_ft = np.load(DUAL_DIR / "oof_ft_transformer_bag3.npy")
    d2 = rl_asym(oof_res) - rl_asym(oof_ft)

    oof_gb = np.load(BANK_DIR / "oof_gb_bag10.npy")
    oof_ohk = np.load(BANK_DIR / "oof_gb_ohk.npy")
    d3 = rl_asym(oof_gb) - rl_asym(oof_ohk)

    oof_l3 = np.load(BANK_DIR / "oof_lgb_diglead_l3.npy")
    oof_l4 = np.load(BANK_DIR / "oof_lgb_diglead_l4.npy")
    d4 = rl_asym(oof_l3) - rl_asym(oof_l4)

    oof_realmlp_bpe = np.load(WENI_DIR / "oof_weni_realmlp_bpe_v2.npy")
    d5 = rl_asym(oof_realmlp_bpe) - z_apex

    oof_stealth = np.load(EXP9_DIR / "oof_stealth_specialist.npy")
    d6 = rl_asym(oof_stealth) - z_apex

    oof_pseudo = np.load(EXP12_DIR / "oof_pseudo_lgb.npy")
    d7 = rl_asym(oof_pseudo) - z_apex

    oof_v3 = np.load(REALMLP_DIR / "oof_realmlp_v3.npy")
    d8 = rl_asym(oof_v3) - z_apex

    # Continuous 8D weights from Nelder-Mead
    w = [0.0279, 0.0671, 0.1636, 0.1441, 0.0176, 0.0143, 0.0006, -0.0120]
    delta_total_oof = (w[0]*d1 + w[1]*d2 + w[2]*d3 + w[3]*d4 + 
                       w[4]*d5 + w[5]*d6 + w[6]*d7 + w[7]*d8)

    # Sigmoid Gating: g(r) = 1 / (1 + exp(-20 * (r - 0.20)))
    gate_oof = 1.0 / (1.0 + np.exp(-20.0 * (r_base_oof - 0.20)))
    z_shield_oof = z_apex + gate_oof * delta_total_oof
    r_shield_oof = (rankdata(z_shield_oof) - 0.5) / len(z_shield_oof)

    # 2. Compute ZALL_16+Z3 Manifold
    zall_tr = compute_zall_16_z3(train)
    zall_te = compute_zall_16_z3(test)
    print(f"ZALL_16+Z3 Train Coverage: {zall_tr.sum():,} ({zall_tr.mean():.2%}) | Frauds: {y[zall_tr].sum()}")
    print(f"ZALL_16+Z3 Test Coverage : {zall_te.sum():,} ({zall_te.mean():.2%})")

    # 5-fold cross validation check
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_frauds = [y[va][zall_tr[va]].sum() for _, va in skf.split(train, y)]
    print(f"Frauds per fold: {fold_frauds} (Total = {sum(fold_frauds)})")
    assert sum(fold_frauds) == 0, "FATAL: Frauds detected in fold!"

    # 3. Calibrate OOF
    oof_shield_v10 = apply_rank_preserving_manifold(r_shield_oof, zall_tr)
    pooled_cv = roc_auc_score(y, oof_shield_v10)
    pr_pooled = average_precision_score(y, oof_shield_v10)
    fold_aucs = [roc_auc_score(y[va], oof_shield_v10[va]) for _, va in skf.split(train, y)]
    mean_fold_cv = np.mean(fold_aucs)
    std_fold_cv = np.std(fold_aucs)

    print("\n" + "=" * 80)
    print("🏆 SOVEREIGN SUMMIT PEAK CV SHIELD V10 METRICS:")
    print(f"  5-Fold Pooled ROC-AUC:   {pooled_cv:.6f} (+{(pooled_cv - 0.952778)*1e5:+.2f} pts over Shield V9)")
    print(f"  5-Fold Pooled PR-AUC:    {pr_pooled:.6f}")
    print(f"  Mean Fold ROC-AUC:       {mean_fold_cv:.6f} (+/- {std_fold_cv:.6f}) (+{(mean_fold_cv - 0.952782)*1e5:+.2f} pts)")
    for f, a in enumerate(fold_aucs):
        print(f"    Fold {f}: {a:.6f}")
    print("=" * 80)

    # 4. Save OOF
    oof_path = OOF_DIR / "oof_sovereign_cv952800_shield_v10.npy"
    np.save(oof_path, oof_shield_v10)
    print(f"Saved Shield V10 OOF: {oof_path}")

    # 5. Build Test Predictions
    print("\nBuilding Test Predictions...")
    sub_hybrid = pd.read_csv(SUB_DIR / "frontier_grand_apex_hybrid_submission.csv")
    z_test_base = rl_asym(sub_hybrid["is_fraud"].values)
    r_test_base = (rankdata(sub_hybrid["is_fraud"].values) - 0.5) / len(sub_hybrid)

    test_tabm = np.load(TABM_DIR / "test_tabm.npy")
    test_dual = np.load(DUAL_DIR / "test_dual_neural_bag3.npy")
    d1_test = rl_asym(test_tabm) - rl_asym(test_dual)

    test_res = np.load(DUAL_DIR / "test_resnet_bag3.npy")
    test_ft = np.load(DUAL_DIR / "test_ft_transformer_bag3.npy")
    d2_test = rl_asym(test_res) - rl_asym(test_ft)

    test_gb = np.load(BANK_DIR / "test_gb_bag10.npy")
    test_ohk = np.load(BANK_DIR / "test_gb_ohk.npy")
    d3_test = rl_asym(test_gb) - rl_asym(test_ohk)

    test_l3 = np.load(BANK_DIR / "test_lgb_diglead_l3.npy")
    test_l4 = np.load(BANK_DIR / "test_lgb_diglead_l4.npy")
    d4_test = rl_asym(test_l3) - rl_asym(test_l4)

    test_realmlp_bpe = np.load(WENI_DIR / "test_weni_realmlp_bpe_v2.npy")
    d5_test = rl_asym(test_realmlp_bpe) - z_test_base

    test_stealth = np.load(EXP9_DIR / "test_stealth_specialist.npy")
    d6_test = rl_asym(test_stealth) - z_test_base

    test_pseudo = np.load(EXP12_DIR / "test_pseudo_lgb.npy")
    d7_test = rl_asym(test_pseudo) - z_test_base

    test_v3 = np.load(REALMLP_DIR / "test_realmlp_v3.npy")
    d8_test = rl_asym(test_v3) - z_test_base

    delta_total_test = (w[0]*d1_test + w[1]*d2_test + w[2]*d3_test + w[3]*d4_test + 
                        w[4]*d5_test + w[5]*d6_test + w[6]*d7_test + w[7]*d8_test)

    gate_test = 1.0 / (1.0 + np.exp(-20.0 * (r_test_base - 0.20)))
    z_shield_test = z_test_base + gate_test * delta_total_test
    r_shield_test = (rankdata(z_shield_test) - 0.5) / len(z_shield_test)

    # Manifold calibrate test
    sub_shield_v10 = apply_rank_preserving_manifold(r_shield_test, zall_te)

    # Assertions
    assert len(sub_shield_v10) == len(sample_sub)
    assert not np.isnan(sub_shield_v10).any()
    assert (sub_shield_v10 >= 0).all() and (sub_shield_v10 <= 1).all()

    sub_path = SUB_DIR / "sovereign_cv952800_shield_v10_submission.csv"
    pd.DataFrame({"id": sample_sub["id"].values, "is_fraud": sub_shield_v10}).to_csv(sub_path, index=False)
    print(f"✅ Generated Test Submission: {sub_path} ({sub_path.stat().st_size / (1024*1024):.2f} MB)")

    # Correlation to Shield V9
    sub_v9 = pd.read_csv(SUB_DIR / "sovereign_cv952782_shield_v9_submission.csv")["is_fraud"].values
    corr = spearmanr(sub_shield_v10, sub_v9)[0]
    print(f"   Spearman correlation to Shield V9: {corr:.6f}")

    # Build Apex V10: 40-quantile risk-band micro-reranker with ZALL_16+Z3
    print("\nGenerating Sovereign Step AB Quantile Risk-Band Apex V10...")
    STEP_AB_DIR = ROOT_DIR / "external_models" / "goodpjw2008_095570"
    CATBOOST_DIR = ROOT_DIR / "code" / "catboost_gpu_v2" / "output"
    EXP6_DIR = ROOT_DIR / "code" / "exp6_multi_shallow_boosters" / "output"
    EXP7_DIR = ROOT_DIR / "code" / "exp7_neural_margin_embeddings" / "output"
    TABM_V3_DIR = ROOT_DIR / "code" / "tabm_gpu_v3" / "output"

    U = lambda v: (rankdata(v) - 0.5) / len(v)
    L = lambda v: np.log(np.clip(U(v), 1e-7, 1 - 1e-7) / (1 - np.clip(U(v), 1e-7, 1 - 1e-7)))

    sub_ab = pd.read_csv(STEP_AB_DIR / "submission_step_ab.csv")["is_fraud"].values
    score = L(sub_ab)

    m_cb = L(np.load(CATBOOST_DIR / "test_catboost_gpu_v2.npy"))
    m_exp6 = L(np.load(EXP6_DIR / "test_exp6_tri_blend.npy"))
    m_exp7 = L(np.load(EXP7_DIR / "test_exp7_neural.npy"))
    m_tabm = L(np.load(TABM_V3_DIR / "test_tabm_pwl_v3.npy"))
    m_exp9 = L(np.load(EXP9_DIR / "test_stealth_specialist_cal.npy"))
    m_pseudo = L(np.load(EXP12_DIR / "test_pseudo_lgb.npy"))

    m_ensemble = (0.25 * m_cb + 0.20 * m_exp6 + 0.20 * m_exp7 + 
                  0.15 * m_tabm + 0.10 * m_exp9 + 0.10 * m_pseudo)

    n_bands = 40
    n_test = len(sample_sub)
    percentile = (rankdata(score) - 0.5) / n_test
    band = np.minimum((percentile * n_bands).astype(int), n_bands - 1)
    centers = (np.arange(n_bands) + 0.5) / n_bands

    median = np.array([np.median(m_ensemble[band == i]) for i in range(n_bands)])
    within_band = m_ensemble - np.interp(percentile, centers, median)

    weight = 0.028
    clip_val = 0.55
    cand_logit = score + weight * np.clip(within_band, -clip_val, clip_val)
    apex_v10 = apply_rank_preserving_manifold(cand_logit, zall_te)

    sub_apex10_path = SUB_DIR / "sovereign_step_ab_riskband_zall16_pseudo_apex_v10_submission.csv"
    pd.DataFrame({"id": sample_sub["id"].values, "is_fraud": apex_v10}).to_csv(sub_apex10_path, index=False)
    print(f"✅ Generated Apex V10 Submission: {sub_apex10_path}")

    # Build Dual-Shield Apex V10 (95% Apex V10 + 5% Shield V10 in power-scaled space)
    print("\nGenerating Sovereign Power-Scaled Dual-Shield Apex V10...")
    alpha = 3.5
    w_shield = 0.05
    z_apex = rl_asym(apex_v10, alpha=alpha)
    z_shield = rl_asym(sub_shield_v10, alpha=alpha)
    z_dual10 = (1.0 - w_shield) * z_apex + w_shield * z_shield
    dual10_calib = apply_rank_preserving_manifold(z_dual10, zall_te)

    sub_dual10_path = SUB_DIR / "sovereign_power_scaled_quad_apex_v10_submission.csv"
    pd.DataFrame({"id": sample_sub["id"].values, "is_fraud": dual10_calib}).to_csv(sub_dual10_path, index=False)
    print(f"✅ Generated Dual-Shield Apex V10 Submission: {sub_dual10_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
