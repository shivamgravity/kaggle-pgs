"""
================================================================================
Evaluation: Integrating Exp 13 Inverted Risk Stream into Sovereign Stack
================================================================================
"""

import time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "dataset"
EXTERNAL_DIR = ROOT_DIR / "external_models" / "artifacts"
TABM_DIR = ROOT_DIR / "code" / "tabm_gpu_v3" / "output"
NEURAL_DIR = ROOT_DIR / "code" / "dual_neural_multiseed" / "output"
EXP9_DIR = ROOT_DIR / "code" / "exp9_stealth_fraud_specialist" / "output"
EXP13_DIR = ROOT_DIR / "code" / "experiments" / "exp13_output"

U = lambda v: (rankdata(v) - 0.5) / len(v)

def fast_auc(r, y_sub):
    n_pos = (y_sub == 1).sum()
    n_neg = len(y_sub) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    return (r[y_sub == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

def main():
    print("=" * 80)
    print("🔬 INTEGRATION ANALYSIS: EXP 13 INVERTED RISK STREAM")
    print("=" * 80)

    train = pd.read_csv(DATA_DIR / "train.csv")
    y = train["is_fraud"].values.astype(int)

    oof_wide = U(np.load(EXTERNAL_DIR / "wide_lm_stack_nested.npy"))
    oof_gbn  = U(np.load(EXTERNAL_DIR / "gbn_bag5_w512_oof.npy"))
    oof_tabm = U(np.load(TABM_DIR / "oof_tabm_pwl_v3.npy"))
    oof_exp9 = U(np.load(EXP9_DIR / "oof_stealth_specialist_cal.npy"))
    oof_res  = U(np.load(NEURAL_DIR / "oof_resnet_bag3.npy"))
    oof_exp13 = U(np.load(EXP13_DIR / "oof_inverted_risk_lgb.npy"))

    models = {
        "Wide_LM_Stack": oof_wide,
        "GBN_Bag5": oof_gbn,
        "TabM_PWL_V3": oof_tabm,
        "Exp9_Focal": oof_exp9,
        "ResNet_Bag3": oof_res,
        "Exp13_InvRisk": oof_exp13
    }

    print("\n--- Individual AUC ---")
    for name, m in models.items():
        auc = roc_auc_score(y, m)
        print(f"  {name:<16}: {auc:.6f}")

    print("\n--- Spearman Rank Correlation with Exp 13 ---")
    for name, m in models.items():
        if name != "Exp13_InvRisk":
            c = spearmanr(oof_exp13, m).statistic
            print(f"  Exp13 vs {name:<15}: {c:.6f} (Diversity: {(1-c)*100:.2f}%)")

    # ZALL_11 Manifold Mask
    clean = ((train['cvv_retry_count'] == 0) & (train['prior_disputes'] == 0) & 
             (~train['is_new_merchant'].astype(bool)) & (~train['is_foreign_transaction'].astype(bool)) & 
             (~train['used_vpn'].astype(bool)) & (~train['ip_country_mismatch'].astype(bool)) & 
             (~train['billing_shipping_mismatch'].astype(bool)) & (~train['is_ai_generated_scam_attempt'].astype(bool))).to_numpy()

    zone1 = train['merchant_risk_score'].to_numpy() < 13.1
    zone2 = (train['velocity_score'].to_numpy() <= 4.1) & (train['merchant_risk_score'].to_numpy() <= 20.0)
    zone34 = clean & (((train['velocity_score'].to_numpy() <= 4.1) & (train['merchant_risk_score'].to_numpy() <= 33.8)) |
                      ((train['velocity_score'].to_numpy() <= 6.0) & (train['merchant_risk_score'].to_numpy() <= 25.0)))
    zone5 = clean & (train['velocity_score'].to_numpy() <= 5.0) & (train['merchant_risk_score'].to_numpy() <= 35.0) & (train['amount_usd'].to_numpy() <= 30.0)
    zone6 = clean & (train['velocity_score'].to_numpy() <= 5.0) & (train['merchant_risk_score'].to_numpy() <= 40.0) & (train['amount_usd'].to_numpy() <= 40.0) & (train['txn_count_last_24h'].to_numpy() <= 1)
    zone7 = clean & (train['velocity_score'].to_numpy() <= 4.0) & (train['merchant_risk_score'].to_numpy() <= 42.0) & (train['amount_usd'].to_numpy() <= 50.0) & (train['txn_count_last_24h'].to_numpy() <= 1)
    zone8 = clean & (train['card_age_months'] >= 48) & (train['merchant_risk_score'] <= 38.0) & (train['velocity_score'] <= 5.0) & (train['amount_usd'] <= 45.0)
    zone9 = clean & (train['velocity_score'] <= 5.0) & (train['merchant_risk_score'] <= 40.0) & (train['amount_usd'] <= 60.0) & (train['txn_count_last_24h'] <= 1)
    card_opened_age = train['customer_age'].to_numpy() - (train['card_age_months'].to_numpy() / 12.0)
    zone10 = clean & (card_opened_age < 18.0) & (train['merchant_risk_score'].to_numpy() <= 35.0) & (train['velocity_score'].to_numpy() <= 7.0)
    zone11 = clean & (train['distance_from_home_km'].to_numpy() <= 10.0) & (train['merchant_risk_score'].to_numpy() <= 38.0) & (train['velocity_score'].to_numpy() <= 4.0) & (train['amount_usd'].to_numpy() <= 50.0)

    zall_11 = zone1 | zone2 | zone34 | zone5 | zone6 | zone7 | zone8 | zone9 | zone10 | zone11

    # Baseline Shield V5 AUC
    shield_v5 = np.load(ROOT_DIR / "oof_preds" / "oof_sovereign_cv952653_shield.npy")
    base_shield_auc = roc_auc_score(y, shield_v5)
    print(f"\nBaseline Sovereign Shield V5 AUC: {base_shield_auc:.6f}")

    # Micro-test blend: 97% Shield V5 + 3% Exp 13
    for w in [0.01, 0.02, 0.03, 0.05, 0.08]:
        blend = (1 - w) * U(shield_v5) + w * oof_exp13
        blend[zall_11] = 0.0
        auc_blend = roc_auc_score(y, blend)
        print(f"Shield V5 + {w*100:4.1f}% Exp 13 + ZALL_11: AUC = {auc_blend:.6f} (Lift: {(auc_blend - base_shield_auc)*1e5:+.2f} pts)")

if __name__ == "__main__":
    main()
