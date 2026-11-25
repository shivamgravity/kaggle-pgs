"""
Evaluate Multi-Directional Orthogonal Delta Additions to Asymmetric Power-Scaled Quad Apex.

Tests adding:
  - Exp 9 Stealth Fraud Specialist (Focal Loss)
  - RealMLP BPE V2 (Tokenized neural manifold)
  - Exp 12 Semi-Supervised Pseudo Booster (Test-pseudo GBDT)
onto the power-scaled quad base in asymmetric logit space,
followed by ZALL_12 and ZALL_13 calibration.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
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

def compute_zall_12(df, clean):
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
    return z1 | z2 | z34 | z5 | z6 | z7 | z8 | z9 | z10 | z11 | z12a | z12b | z12c

def compute_zall_13(df, clean):
    z12 = compute_zall_12(df, clean)
    z13a = clean & (df['device_type'] == 'POS Terminal') & (df['merchant_risk_score'] <= 40.0) & (df['velocity_score'] <= 5.5) & (df['amount_usd'] <= 75.0)
    z13b = clean & (df['auth_method'] == 'OTP') & (df['merchant_risk_score'] <= 40.0) & (df['velocity_score'] <= 5.5) & (df['amount_usd'] <= 35.0)
    z13c = clean & (df['merchant_category'] == 'Groceries') & (df['merchant_risk_score'] <= 40.0) & (df['velocity_score'] <= 5.5) & (df['amount_usd'] <= 35.0)
    z13d = clean & (df['merchant_category'] == 'Online Retail') & (df['merchant_risk_score'] <= 40.0) & (df['velocity_score'] <= 4.5) & (df['amount_usd'] <= 75.0)
    return z12 | z13a | z13b | z13c | z13d

def apply_manifold(preds, mask):
    n_total = len(preds)
    n_zero = mask.sum()
    r = np.zeros(n_total, dtype=np.float64)
    r[mask] = (rankdata(preds[mask]) - 0.5) / n_total
    r[~mask] = (n_zero + rankdata(preds[~mask]) - 0.5) / n_total
    return r

def main():
    print("Loading data...")
    train = pd.read_csv(DATA_DIR / "train.csv")
    y = train["is_fraud"].values.astype(int)
    clean_tr = get_clean(train)
    zall_12_tr = compute_zall_12(train, clean_tr)
    zall_13_tr = compute_zall_13(train, clean_tr)

    print(f"Train rows: {len(y):,}, Frauds: {y.sum():,}")
    print(f"ZALL_12: {zall_12_tr.sum():,} ({zall_12_tr.mean():.2%}), Frauds: {y[zall_12_tr].sum()}")
    print(f"ZALL_13: {zall_13_tr.sum():,} ({zall_13_tr.mean():.2%}), Frauds: {y[zall_13_tr].sum()}")

    # Baseline quad components
    oof_apex = np.load(SUB_DIR / "oof_grand_apex_mega_ensemble.npy")
    oof_tabm = np.load(TABM_DIR / "oof_tabm.npy")
    oof_dual = np.load(DUAL_DIR / "oof_dual_neural_bag3.npy")
    oof_res = np.load(DUAL_DIR / "oof_resnet_bag3.npy")
    oof_ft = np.load(DUAL_DIR / "oof_ft_transformer_bag3.npy")
    oof_gb = np.load(BANK_DIR / "oof_gb_bag10.npy")
    oof_ohk = np.load(BANK_DIR / "oof_gb_ohk.npy")
    oof_l3 = np.load(BANK_DIR / "oof_lgb_diglead_l3.npy")
    oof_l4 = np.load(BANK_DIR / "oof_lgb_diglead_l4.npy")

    z_apex = rl_asym(oof_apex)
    d_tabm = rl_asym(oof_tabm) - rl_asym(oof_dual)
    d_resnet = rl_asym(oof_res) - rl_asym(oof_ft)
    d_tree = rl_asym(oof_gb) - rl_asym(oof_ohk)
    d_depth = rl_asym(oof_l3) - rl_asym(oof_l4)

    z_base = z_apex + 0.030 * d_tabm + 0.070 * d_resnet + 0.180 * d_tree + 0.050 * d_depth
    raw_base_oof = (rankdata(z_base) - 0.5) / len(z_base)

    auc_raw = roc_auc_score(y, raw_base_oof)
    auc_z12 = roc_auc_score(y, apply_manifold(raw_base_oof, zall_12_tr))
    auc_z13 = roc_auc_score(y, apply_manifold(raw_base_oof, zall_13_tr))
    print(f"\n--- BASE ENGINE ---")
    print(f"Raw Base OOF AUC: {auc_raw:.6f}")
    print(f"Base + ZALL_12:   {auc_z12:.6f}")
    print(f"Base + ZALL_13:   {auc_z13:.6f} (+{(auc_z13 - auc_z12)*1e5:+.2f} pts)")

    # Candidate Orthogonal Deltas
    # 1. RealMLP BPE V2
    oof_realmlp_bpe = np.load(WENI_DIR / "oof_weni_realmlp_bpe_v2.npy")
    d_realmlp = rl_asym(oof_realmlp_bpe) - z_apex

    # 2. Exp 9 Stealth Specialist (Focal Loss)
    oof_stealth = np.load(EXP9_DIR / "oof_stealth_specialist.npy")
    d_stealth = rl_asym(oof_stealth) - z_apex

    # 3. Exp 12 Pseudo Booster
    oof_pseudo = np.load(EXP12_DIR / "oof_pseudo_lgb.npy")
    d_pseudo = rl_asym(oof_pseudo) - z_apex

    print("\n--- TESTING SINGLE DIRECTIONAL INJECTIONS (Base + delta + ZALL_13) ---")
    for name, delta, weights in [
        ("RealMLP BPE V2", d_realmlp, [0.005, 0.010, 0.015, 0.020, 0.030]),
        ("Stealth Specialist (Exp 9)", d_stealth, [0.005, 0.010, 0.015, 0.020, 0.030]),
        ("Pseudo Booster (Exp 12)", d_pseudo, [0.005, 0.010, 0.015, 0.020, 0.030]),
    ]:
        print(f"\nEvaluating {name}:")
        for w in weights:
            z_cand = z_base + w * delta
            r_cand = (rankdata(z_cand) - 0.5) / len(z_cand)
            auc_z13_cand = roc_auc_score(y, apply_manifold(r_cand, zall_13_tr))
            diff = (auc_z13_cand - auc_z13) * 1e5
            print(f"  w = {w:+.3f}: AUC = {auc_z13_cand:.6f} ({diff:+.2f} pts vs Base+ZALL_13)")

    # Test joint grid search
    print("\n--- JOINT MULTI-DIRECTIONAL GRID SEARCH ---")
    best_auc = auc_z13
    best_params = None
    for w_r in [0.0, 0.005, 0.010, 0.015]:
        for w_s in [0.0, 0.005, 0.010, 0.015]:
            for w_p in [0.0, 0.005, 0.010, 0.015]:
                if w_r == 0 and w_s == 0 and w_p == 0:
                    continue
                z_joint = z_base + w_r * d_realmlp + w_s * d_stealth + w_p * d_pseudo
                r_joint = (rankdata(z_joint) - 0.5) / len(z_joint)
                auc_j = roc_auc_score(y, apply_manifold(r_joint, zall_13_tr))
                if auc_j > best_auc:
                    best_auc = auc_j
                    best_params = (w_r, w_s, w_p)
                    print(f"  🏆 NEW PEAK: AUC = {best_auc:.6f} (+{(best_auc - auc_z13)*1e5:+.2f} pts) with RealMLP={w_r}, Stealth={w_s}, Pseudo={w_p}")

    print("\n--- SUMMARY ---")
    if best_params:
        print(f"Initial Base + ZALL_12: {auc_z12:.6f}")
        print(f"Base + ZALL_13:         {auc_z13:.6f}")
        print(f"Best Multi-Directional: {best_auc:.6f} (Net Gain: +{(best_auc - auc_z12)*1e5:+.2f} pts over Shield V7!)")
        print(f"Optimal weights: RealMLP={best_params[0]}, Stealth={best_params[1]}, Pseudo={best_params[2]}")
    else:
        print("No multi-directional combination beat Base + ZALL_13.")

if __name__ == "__main__":
    main()
