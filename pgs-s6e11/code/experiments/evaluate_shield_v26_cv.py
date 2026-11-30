import json, time
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
from pathlib import Path

ROOT_DIR = Path("pgs-s6e11")
DATA_DIR = ROOT_DIR / "dataset"
EXP_DIR = ROOT_DIR / "code/experiments"
SUB_DIR = ROOT_DIR / "submission"

train = pd.read_csv(DATA_DIR / "train.csv")
y = train["is_fraud"].values.astype(int)
n_train = len(y)

z21_tr = np.load(EXP_DIR / "zall_21_train_mask.npy")
z22_tr = np.load(EXP_DIR / "zall22_union_train_mask.npy")

print(f"Loaded train: {n_train:,} rows. Fraud count: {y.sum():,}")
print(f"ZALL_21: {z21_tr.sum():,} rows (Frauds: {y[z21_tr].sum()})")
print(f"ZALL_22: {z22_tr.sum():,} rows (Frauds: {y[z22_tr].sum()})")

# Load V25 parameters
with open(EXP_DIR / "shield_v25_params.json", "r") as f:
    p25 = json.load(f)

w = np.array(p25["weights"])
alpha = p25["alpha"]
r0 = p25["r0"]
k = p25["k"]

def rl_asym(r, alpha_val):
    r_scaled = r ** alpha_val
    r_scaled = np.clip(r_scaled, 1e-7, 1.0 - 1e-7)
    return np.log(r_scaled / (1.0 - r_scaled))

def apply_rank_preserving_manifold(preds, mask):
    n_total = len(preds)
    n_zero = mask.sum()
    r = np.zeros(n_total, dtype=np.float64)
    r[mask] = (rankdata(preds[mask]) - 0.5) / n_total
    r[~mask] = (n_zero + rankdata(preds[~mask]) - 0.5) / n_total
    return r

# Reconstruct training basis D
# To be fast and exact, we load the components and compute D:
import sys
sys.path.append(str(ROOT_DIR / "code/hybrid_blend"))

# Load base components
TABM_DIR = ROOT_DIR / "code/tabm_gpu/output"
TABM_V3_DIR = ROOT_DIR / "code/tabm_gpu_v3/output"
DUAL_DIR = ROOT_DIR / "code/dual_neural_multiseed/output"
BANK_DIR = ROOT_DIR / "external_models/oof_bank"
WENI_DIR = ROOT_DIR / "external_models/weni_bpe_pack"
EXP9_DIR = ROOT_DIR / "code/exp9_stealth_fraud_specialist/output"
EXP12_DIR = ROOT_DIR / "code/experiments/exp12_output"
EXP14_DIR = ROOT_DIR / "code/experiments/exp14_output"
REALMLP_DIR = ROOT_DIR / "code/realmlp_gpu_v3/output"
CATBOOST_DIR = ROOT_DIR / "code/catboost_gpu_v2/output"
YK_DIR = ROOT_DIR / "external_models/yekenot_tabm_pytabkit"
EXP7_DIR = ROOT_DIR / "code/exp7_neural_margin_embeddings/output"
BIZZI_DIR = ROOT_DIR / "external_models/bizziberri"
TABPFN_DIR = ROOT_DIR / "external_models/tabpfn"
MEGAYAK_DIG_DIR = ROOT_DIR / "external_models/megayak_digit"
AREEB_DIR = ROOT_DIR / "external_models/areebbb_095794"
AREEB99_DIR = ROOT_DIR / "external_models/areebbb_095799"
EXT_DIR = ROOT_DIR / "external_models"
ART_DIR = ROOT_DIR / "external_models/artifacts"
PINNED_DIR = ROOT_DIR / "external_models/pinned_inputs"

oof_apex = np.load(SUB_DIR / "oof_grand_apex_mega_ensemble.npy")
r_apex = (rankdata(oof_apex) - 0.5) / n_train
z_apx = rl_asym(r_apex, alpha)

oof_tabm = np.load(TABM_DIR / "oof_tabm.npy")
oof_dual = np.load(DUAL_DIR / "oof_dual_neural_bag3.npy")
d1 = rl_asym((rankdata(oof_tabm)-0.5)/n_train, alpha) - rl_asym((rankdata(oof_dual)-0.5)/n_train, alpha)

oof_res = np.load(DUAL_DIR / "oof_resnet_bag3.npy")
oof_ft = np.load(DUAL_DIR / "oof_ft_transformer_bag3.npy")
d2 = rl_asym((rankdata(oof_res)-0.5)/n_train, alpha) - rl_asym((rankdata(oof_ft)-0.5)/n_train, alpha)

oof_gb = np.load(BANK_DIR / "oof_gb_bag10.npy")
oof_ohk = np.load(BANK_DIR / "oof_gb_ohk.npy")
d3 = rl_asym((rankdata(oof_gb)-0.5)/n_train, alpha) - rl_asym((rankdata(oof_ohk)-0.5)/n_train, alpha)

oof_l3 = np.load(BANK_DIR / "oof_lgb_diglead_l3.npy")
oof_l4 = np.load(BANK_DIR / "oof_lgb_diglead_l4.npy")
d4 = rl_asym((rankdata(oof_l3)-0.5)/n_train, alpha) - rl_asym((rankdata(oof_l4)-0.5)/n_train, alpha)

oof_bpe = np.load(WENI_DIR / "oof_weni_realmlp_bpe_v2.npy")
d5 = rl_asym((rankdata(oof_bpe)-0.5)/n_train, alpha) - z_apx

oof_stealth = np.load(EXP9_DIR / "oof_stealth_specialist.npy")
d6 = rl_asym((rankdata(oof_stealth)-0.5)/n_train, alpha) - z_apx

oof_pseudo = np.load(EXP12_DIR / "oof_pseudo_lgb.npy")
d7 = rl_asym((rankdata(oof_pseudo)-0.5)/n_train, alpha) - z_apx

oof_v3 = np.load(REALMLP_DIR / "oof_realmlp_v3.npy")
d8 = rl_asym((rankdata(oof_v3)-0.5)/n_train, alpha) - z_apx

oof_exp14_delta = np.load(EXP14_DIR / "oof_exp14_specialist_delta.npy")
d9 = oof_exp14_delta - float(np.median(oof_exp14_delta))

oof_cb = np.load(CATBOOST_DIR / "oof_catboost_gpu_v2.npy")
d10 = rl_asym((rankdata(oof_cb)-0.5)/n_train, alpha) - z_apx

df_yk = pd.read_csv(YK_DIR / "oof_preds.csv")
d11 = rl_asym((rankdata(df_yk["is_fraud"].values)-0.5)/n_train, alpha) - z_apx

oof_exp7 = np.load(EXP7_DIR / "oof_exp7_neural.npy")
d12 = rl_asym((rankdata(oof_exp7)-0.5)/n_train, alpha) - z_apx

oof_gbe = np.load(BANK_DIR / "oof_gbe_bag3.npy")
oof_gbx = np.load(BANK_DIR / "oof_gbx_bag5.npy")
d13 = rl_asym((rankdata(oof_gbe)-0.5)/n_train, alpha) - rl_asym((rankdata(oof_gbx)-0.5)/n_train, alpha)

b_df = pd.read_csv(BIZZI_DIR / "oof.csv")
r_bizzi_lgb4 = (rankdata(b_df["lgb4"].values) - 0.5) / n_train
r_bizzi_xgb2 = (rankdata(b_df["xgb2"].values) - 0.5) / n_train
r_bizzi_glm = (rankdata(b_df["glmboost"].values) - 0.5) / n_train
d14 = rl_asym(r_bizzi_lgb4, alpha) - z_apx
d15 = rl_asym(r_bizzi_xgb2, alpha) - z_apx

oof_tabm_pwl = np.load(TABM_V3_DIR / "oof_tabm_pwl_v3.npy")
r_tabm_pwl = (rankdata(oof_tabm_pwl) - 0.5) / n_train
d16 = rl_asym(r_tabm_pwl, alpha) - z_apx

d17 = rl_asym(r_bizzi_glm, alpha) - rl_asym(r_bizzi_xgb2, alpha)
d18 = rl_asym(r_tabm_pwl, alpha) - rl_asym(r_bizzi_lgb4, alpha)

oof_lgb_l2 = np.load(BANK_DIR / "oof_lgb_diglead_l2.npy")
r_lgb_l2 = (rankdata(oof_lgb_l2) - 0.5) / n_train
d19 = rl_asym(r_lgb_l2, alpha) - rl_asym((rankdata(oof_l4)-0.5)/n_train, alpha)

oof_weni_tabm_bpe = np.load(WENI_DIR / "oof_weni_tabm_bpe.npy")
r_weni_tabm_bpe = (rankdata(oof_weni_tabm_bpe) - 0.5) / n_train
d20 = rl_asym(r_weni_tabm_bpe, alpha) - rl_asym(r_tabm_pwl, alpha)

oof_ebm_dig = np.load(BANK_DIR / "oof_ebm_dig_bag.npy")
d21 = rl_asym((rankdata(oof_ebm_dig)-0.5)/n_train, alpha) - z_apx

oof_realmlp_dig = np.load(BANK_DIR / "oof_realmlp_dig.npy")
d22 = rl_asym((rankdata(oof_realmlp_dig)-0.5)/n_train, alpha) - z_apx

d23 = (d17 * d18) / (np.std(d17 * d18) + 1e-7)
d24 = (d18 * d19) / (np.std(d18 * d19) + 1e-7)

oof_realmlp_rawdig = np.load(BANK_DIR / "oof_realmlp_rawdig.npy")
d25 = rl_asym((rankdata(oof_realmlp_rawdig)-0.5)/n_train, alpha) - z_apx

tabpfn_df = pd.read_csv(TABPFN_DIR / "pair_oof_v4_lgb_tuned.csv")
d26 = rl_asym((rankdata(tabpfn_df["is_fraud"].values)-0.5)/n_train, alpha) - z_apx

d27 = (d1 * d26) / (np.std(d1 * d26) + 1e-7)
d28 = (d2 * d25) / (np.std(d2 * d25) + 1e-7)

oof_my_cnt = np.load(MEGAYAK_DIG_DIR / "oof_glm_cnt.npy")
d29 = rl_asym((rankdata(oof_my_cnt)-0.5)/n_train, alpha) - z_apx

d30 = (d20 * d21) / (np.std(d20 * d21) + 1e-7)
d31 = (d3 * d26) / (np.std(d3 * d26) + 1e-7)
d32 = (d5 * d21) / (np.std(d5 * d21) + 1e-7)
d33 = (d26 * d2) / (np.std(d26 * d2) + 1e-7)
d34 = (np.tanh(d1) * d26) / (np.std(np.tanh(d1) * d26) + 1e-7)
d35 = (np.maximum(0, d27) - np.maximum(0, -d28)) / (np.std(np.maximum(0, d27) - np.maximum(0, -d28)) + 1e-7)

n30_df = pd.read_csv(AREEB_DIR / "n30_oof.csv").sort_values("id")
xgb_oof = n30_df["xgb_oof"].values
d36 = (rl_asym((rankdata(xgb_oof)-0.5)/n_train, alpha) - z_apx) / (np.std(rl_asym((rankdata(xgb_oof)-0.5)/n_train, alpha) - z_apx) + 1e-7)

lm_oof = n30_df["lm_oof"].values
d_lm_tr = rl_asym((rankdata(lm_oof)-0.5)/n_train, alpha) - z_apx
std_d37 = float(np.std(d_lm_tr) + 1e-7)
d37 = d_lm_tr / std_d37
d38 = (d_lm_tr * d1) / (np.std(d_lm_tr * d1) + 1e-7)

dk_df = pd.read_csv(PINNED_DIR / "davutkursun_xgb_glm_bag_oof.csv").sort_values("id")
d_dk_tr = rl_asym((rankdata(dk_df["pred"].values)-0.5)/n_train, alpha) - z_apx
d39 = (d_dk_tr * d26) / (np.std(d_dk_tr * d26) + 1e-7)
d40 = d_dk_tr / (np.std(d_dk_tr) + 1e-7)

cal_oof = n30_df["calibrated_oof"].values
d_cal_tr = rl_asym((rankdata(cal_oof)-0.5)/n_train, alpha) - z_apx
d41 = d_cal_tr / (np.std(d_cal_tr) + 1e-7)
d42 = (d_cal_tr * d26) / (np.std(d_cal_tr * d26) + 1e-7)

support_oof_df = pd.read_csv(AREEB99_DIR / "n29_support_oof.csv").sort_values("id")
support_dist_tr = support_oof_df["support_distance"].values
d_tanh_dist_tr = np.tanh(support_dist_tr / 5.0)
d_tanh_dist_norm_tr = (d_tanh_dist_tr - np.mean(d_tanh_dist_tr)) / (np.std(d_tanh_dist_tr) + 1e-7)

d43 = (d_tanh_dist_norm_tr * d37) / (np.std(d_tanh_dist_norm_tr * d37) + 1e-7)
d44 = (d_lm_tr * d26) / (np.std(d_lm_tr * d26) + 1e-7)
d45 = d_tanh_dist_norm_tr

oof_lm7 = np.load(EXT_DIR / "lm7_oof_5fold.npy")
d_lm7_tr = rl_asym((rankdata(oof_lm7) - 0.5) / n_train, alpha) - z_apx
std_d46 = float(np.std(d_lm7_tr) + 1e-7)
d46 = d_lm7_tr / std_d46
d47 = (d_tanh_dist_norm_tr * d46) / (np.std(d_tanh_dist_norm_tr * d46) + 1e-7)

oof_rmlp_allcat = np.load(BANK_DIR / "oof_realmlp_allcat.npy")
d_rmlp_tr = rl_asym((rankdata(oof_rmlp_allcat) - 0.5) / n_train, alpha) - z_apx
d48 = (d_rmlp_tr * d1) / (np.std(d_rmlp_tr * d1) + 1e-7)
d49 = (d46 * d26) / (np.std(d46 * d26) + 1e-7)

oof_bpe_cat3 = np.load(WENI_DIR / "oof_weni_bpe_cat_d3.npy")
d_bpe_cat3_tr = rl_asym((rankdata(oof_bpe_cat3) - 0.5) / n_train, alpha) - z_apx
bpe_cat3_norm_tr = d_bpe_cat3_tr / (np.std(d_bpe_cat3_tr) + 1e-7)
d50 = (d46 * bpe_cat3_norm_tr) / (np.std(d46 * bpe_cat3_norm_tr) + 1e-7)

oof_wide_lm = np.load(ART_DIR / "wide_lm_stack_nested.npy")
d_wide_lm_tr = rl_asym((rankdata(oof_wide_lm) - 0.5) / n_train, alpha) - z_apx
wide_lm_norm_tr = d_wide_lm_tr / (np.std(d_wide_lm_tr) + 1e-7)
d51 = (wide_lm_norm_tr * d1) / (np.std(wide_lm_norm_tr * d1) + 1e-7)

gate_upper_tr = 1.0 / (1.0 + np.exp(-30.0 * (r_apex - 0.70)))
d52 = (gate_upper_tr * d_tanh_dist_norm_tr) / (np.std(gate_upper_tr * d_tanh_dist_norm_tr) + 1e-7)
d53 = (wide_lm_norm_tr * d_tanh_dist_norm_tr) / (np.std(wide_lm_norm_tr * d_tanh_dist_norm_tr) + 1e-7)
d54 = wide_lm_norm_tr

oof_bpe_lgb4 = np.load(WENI_DIR / "oof_weni_bpe_lgb_l4.npy")
d55 = (rl_asym((rankdata(oof_bpe_lgb4) - 0.5) / n_train, alpha) - z_apx) / (np.std(rl_asym((rankdata(oof_bpe_lgb4) - 0.5) / n_train, alpha) - z_apx) + 1e-7)

df_tpcat_tr = pd.read_csv(TABPFN_DIR / "pair_oof_v4_cat_tuned.csv")
d56 = (rl_asym((rankdata(df_tpcat_tr["is_fraud"].values) - 0.5) / n_train, alpha) - z_apx) / (np.std(rl_asym((rankdata(df_tpcat_tr["is_fraud"].values) - 0.5) / n_train, alpha) - z_apx) + 1e-7)

df_tpxgb_tr = pd.read_csv(TABPFN_DIR / "pair_oof_v4_xgb_tuned.csv")
tpxgb_norm_tr = (rl_asym((rankdata(df_tpxgb_tr["is_fraud"].values) - 0.5) / n_train, alpha) - z_apx) / (np.std(rl_asym((rankdata(df_tpxgb_tr["is_fraud"].values) - 0.5) / n_train, alpha) - z_apx) + 1e-7)
d57 = (d46 * tpxgb_norm_tr) / (np.std(d46 * tpxgb_norm_tr) + 1e-7)

d_all = [
    d1, d2, d3, d4, d5, d6, d7, d8, d9, d10,
    d11, d12, d13, d14, d15, d16, d17, d18, d19, d20,
    d21, d22, d23, d24, d25, d26, d27, d28, d29, d30,
    d31, d32, d33, d34, d35, d36, d37, d38, d39, d40,
    d41, d42, d43, d44, d45, d46, d47, d48, d49,
    d50, d51, d52, d53, d54, d55, d56, d57
]
assert len(d_all) == 57

# Compute unmasked Shield V25 raw prediction
delta_tr = sum(w[i] * d_all[i] for i in range(57))
gate_tr = 1.0 / (1.0 + np.exp(-k * (r_apex - r0)))
z_shield_tr = z_apx + gate_tr * delta_tr
r_shield_raw = (rankdata(z_shield_tr) - 0.5) / n_train

# Evaluate under ZALL_21 vs ZALL_22 Union
r_shield_z21 = apply_rank_preserving_manifold(r_shield_raw, z21_tr)
r_shield_z22 = apply_rank_preserving_manifold(r_shield_raw, z22_tr)

auc_raw = roc_auc_score(y, r_shield_raw)
auc_z21 = roc_auc_score(y, r_shield_z21)
auc_z22 = roc_auc_score(y, r_shield_z22)

ap_z21 = average_precision_score(y, r_shield_z21)
ap_z22 = average_precision_score(y, r_shield_z22)

print("\n" + "=" * 80)
print("🚀 EVALUATING SHIELD V25 UNDER ZALL_21 VS ZALL_22 UNION MANIFOLD")
print("=" * 80)
print(f"Raw Shield V25 OOF AUC (No Manifold): {auc_raw:.6f}")
print(f"Shield V25 with ZALL_21 Manifold:     {auc_z21:.6f} (Baseline Record)")
print(f"Shield V25 with ZALL_22 Union:        {auc_z22:.6f} (+{(auc_z22 - auc_z21)*1e5:+.2f} pts lift!)")
print(f"PR-AUC (Average Precision):           {ap_z21:.6f} -> {ap_z22:.6f} (+{(ap_z22 - ap_z21)*1e5:+.2f} pts)")

# Compute 5-fold breakdown
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_aucs_z21 = []
fold_aucs_z22 = []
for fold, (fit_idx, val_idx) in enumerate(skf.split(train, y)):
    y_val = y[val_idx]
    f_z21 = roc_auc_score(y_val, r_shield_z21[val_idx])
    f_z22 = roc_auc_score(y_val, r_shield_z22[val_idx])
    fold_aucs_z21.append(f_z21)
    fold_aucs_z22.append(f_z22)
    print(f"  Fold {fold}: Z21={f_z21:.6f} -> Z22={f_z22:.6f} (+{(f_z22 - f_z21)*1e5:+.2f} pts)")

print("-" * 80)
print(f"Mean 5-Fold AUC: Z21={np.mean(fold_aucs_z21):.6f} -> Z22={np.mean(fold_aucs_z22):.6f} (+{(np.mean(fold_aucs_z22) - np.mean(fold_aucs_z21))*1e5:+.2f} pts)")
print(f"Std 5-Fold AUC:  Z21={np.std(fold_aucs_z21):.6f} -> Z22={np.std(fold_aucs_z22):.6f}")
print("=" * 80)
