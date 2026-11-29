#!/usr/bin/env python3
"""
================================================================================
Screening New Candidate Basis Vectors for Shield V24 (Baseline: 45D Shield V23)
Baseline CV: 0.953370 under Gold-Standard ZALL_21 Manifold.
================================================================================
"""

import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "dataset"
EXP_DIR = ROOT_DIR / "code/experiments"
SUB_DIR = ROOT_DIR / "submission"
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
PINNED_DIR = ROOT_DIR / "external_models/pinned_inputs"
EXT_DIR = ROOT_DIR / "external_models"

def main():
    t0 = time.time()
    print("=" * 80, flush=True)
    print("🔍 SCREENING NEW BASIS VECTORS FOR SHIELD V24 (BASELINE: 45D SHIELD V23)", flush=True)
    print("=" * 80, flush=True)

    train = pd.read_csv(DATA_DIR / "train.csv")
    y = train["is_fraud"].values.astype(int)
    n_train = len(y)

    zall21_mask = np.load(EXP_DIR / "zall_21_train_mask.npy")
    print(f"ZALL_21 Manifold Active: {zall21_mask.sum():,} ({zall21_mask.mean():.2%}) | Frauds: {y[zall21_mask].sum()}", flush=True)

    with open(EXP_DIR / "shield_v23_params.json", "r") as f:
        p23 = json.load(f)

    w23 = np.array(p23["weights"])
    alpha = p23["alpha"]
    r0 = p23["r0"]
    k = p23["k"]
    base_auc_target = p23["pooled_auc"]

    def rl_asym(r, alpha_val):
        r_scaled = r ** alpha_val
        r_scaled = np.clip(r_scaled, 1e-7, 1.0 - 1e-7)
        return np.log(r_scaled / (1.0 - r_scaled))

    def apply_manifold(preds: np.ndarray, mask: np.ndarray) -> np.ndarray:
        n_total = len(preds)
        n_zero = mask.sum()
        r = np.zeros(n_total, dtype=np.float64)
        r[mask] = (rankdata(preds[mask]) - 0.5) / n_total
        r[~mask] = (n_zero + rankdata(preds[~mask]) - 0.5) / n_total
        return r

    print("Loading component rank data...", flush=True)
    oof_apex = np.load(SUB_DIR / "oof_grand_apex_mega_ensemble.npy")
    r_apex = (rankdata(oof_apex) - 0.5) / n_train

    oof_tabm = np.load(TABM_DIR / "oof_tabm.npy")
    r_tabm = (rankdata(oof_tabm) - 0.5) / n_train

    oof_dual = np.load(DUAL_DIR / "oof_dual_neural_bag3.npy")
    r_dual = (rankdata(oof_dual) - 0.5) / n_train

    oof_res = np.load(DUAL_DIR / "oof_resnet_bag3.npy")
    r_res = (rankdata(oof_res) - 0.5) / n_train

    oof_ft = np.load(DUAL_DIR / "oof_ft_transformer_bag3.npy")
    r_ft = (rankdata(oof_ft) - 0.5) / n_train

    oof_gb = np.load(BANK_DIR / "oof_gb_bag10.npy")
    r_gb = (rankdata(oof_gb) - 0.5) / n_train

    oof_ohk = np.load(BANK_DIR / "oof_gb_ohk.npy")
    r_ohk = (rankdata(oof_ohk) - 0.5) / n_train

    oof_l3 = np.load(BANK_DIR / "oof_lgb_diglead_l3.npy")
    r_l3 = (rankdata(oof_l3) - 0.5) / n_train

    oof_l4 = np.load(BANK_DIR / "oof_lgb_diglead_l4.npy")
    r_l4 = (rankdata(oof_l4) - 0.5) / n_train

    oof_bpe = np.load(WENI_DIR / "oof_weni_realmlp_bpe_v2.npy")
    r_bpe = (rankdata(oof_bpe) - 0.5) / n_train

    oof_stealth = np.load(EXP9_DIR / "oof_stealth_specialist.npy")
    r_stealth = (rankdata(oof_stealth) - 0.5) / n_train

    oof_pseudo = np.load(EXP12_DIR / "oof_pseudo_lgb.npy")
    r_pseudo = (rankdata(oof_pseudo) - 0.5) / n_train

    oof_v3 = np.load(REALMLP_DIR / "oof_realmlp_v3.npy")
    r_v3 = (rankdata(oof_v3) - 0.5) / n_train

    oof_exp14_delta = np.load(EXP14_DIR / "oof_exp14_specialist_delta.npy")
    d_exp14 = oof_exp14_delta - float(np.median(oof_exp14_delta))

    oof_cb = np.load(CATBOOST_DIR / "oof_catboost_gpu_v2.npy")
    r_cb = (rankdata(oof_cb) - 0.5) / n_train

    df_yk = pd.read_csv(YK_DIR / "oof_preds.csv")
    r_yk = (rankdata(df_yk["is_fraud"].values) - 0.5) / n_train

    oof_exp7 = np.load(EXP7_DIR / "oof_exp7_neural.npy")
    r_exp7 = (rankdata(oof_exp7) - 0.5) / n_train

    oof_gbe = np.load(BANK_DIR / "oof_gbe_bag3.npy")
    r_gbe = (rankdata(oof_gbe) - 0.5) / n_train

    oof_gbx = np.load(BANK_DIR / "oof_gbx_bag5.npy")
    r_gbx = (rankdata(oof_gbx) - 0.5) / n_train

    b_df = pd.read_csv(BIZZI_DIR / "oof.csv")
    r_bizzi_lgb4 = (rankdata(b_df["lgb4"].values) - 0.5) / n_train
    r_bizzi_xgb2 = (rankdata(b_df["xgb2"].values) - 0.5) / n_train
    r_bizzi_glm = (rankdata(b_df["glmboost"].values) - 0.5) / n_train

    oof_tabm_pwl = np.load(TABM_V3_DIR / "oof_tabm_pwl_v3.npy")
    r_tabm_pwl = (rankdata(oof_tabm_pwl) - 0.5) / n_train

    oof_lgb_l2 = np.load(BANK_DIR / "oof_lgb_diglead_l2.npy")
    r_lgb_l2 = (rankdata(oof_lgb_l2) - 0.5) / n_train

    oof_weni_tabm_bpe = np.load(WENI_DIR / "oof_weni_tabm_bpe.npy")
    r_weni_tabm_bpe = (rankdata(oof_weni_tabm_bpe) - 0.5) / n_train

    oof_ebm_dig = np.load(BANK_DIR / "oof_ebm_dig_bag.npy")
    r_ebm_dig = (rankdata(oof_ebm_dig) - 0.5) / n_train

    oof_realmlp_dig = np.load(BANK_DIR / "oof_realmlp_dig.npy")
    r_realmlp_dig = (rankdata(oof_realmlp_dig) - 0.5) / n_train

    oof_realmlp_rawdig = np.load(BANK_DIR / "oof_realmlp_rawdig.npy")
    r_realmlp_rawdig = (rankdata(oof_realmlp_rawdig) - 0.5) / n_train

    tabpfn_df = pd.read_csv(TABPFN_DIR / "pair_oof_v4_lgb_tuned.csv")
    r_tabpfn = (rankdata(tabpfn_df["is_fraud"].values) - 0.5) / n_train

    oof_my_cnt = np.load(MEGAYAK_DIG_DIR / "oof_glm_cnt.npy")
    r_my_cnt = (rankdata(oof_my_cnt) - 0.5) / n_train

    n30_df = pd.read_csv(AREEB_DIR / "n30_oof.csv").sort_values("id")
    r_xgb = (rankdata(n30_df["xgb_oof"].values) - 0.5) / n_train
    r_lm = (rankdata(n30_df["lm_oof"].values) - 0.5) / n_train
    r_cal = (rankdata(n30_df["calibrated_oof"].values) - 0.5) / n_train

    dk_df = pd.read_csv(PINNED_DIR / "davutkursun_xgb_glm_bag_oof.csv").sort_values("id")
    r_dk = (rankdata(dk_df["pred"].values) - 0.5) / n_train

    support_oof_df = pd.read_csv(AREEB99_DIR / "n29_support_oof.csv").sort_values("id")
    support_dist = support_oof_df["support_distance"].values
    d_tanh_dist = np.tanh(support_dist / 5.0)
    d_tanh_dist_norm = (d_tanh_dist - np.mean(d_tanh_dist)) / (np.std(d_tanh_dist) + 1e-7)

    # Build 45D Basis
    print("Reconstructing 45D Shield V23 base engine...", flush=True)
    z_apx = rl_asym(r_apex, alpha)

    d1 = rl_asym(r_tabm, alpha) - rl_asym(r_dual, alpha)
    d2 = rl_asym(r_res, alpha) - rl_asym(r_ft, alpha)
    d3 = rl_asym(r_gb, alpha) - rl_asym(r_ohk, alpha)
    d4 = rl_asym(r_l3, alpha) - rl_asym(r_l4, alpha)
    d5 = rl_asym(r_bpe, alpha) - z_apx
    d6 = rl_asym(r_stealth, alpha) - z_apx
    d7 = rl_asym(r_pseudo, alpha) - z_apx
    d8 = rl_asym(r_v3, alpha) - z_apx
    d9 = d_exp14
    d10 = rl_asym(r_cb, alpha) - z_apx
    d11 = rl_asym(r_yk, alpha) - z_apx
    d12 = rl_asym(r_exp7, alpha) - z_apx
    d13 = rl_asym(r_gbe, alpha) - rl_asym(r_gbx, alpha)
    d14 = rl_asym(r_bizzi_lgb4, alpha) - z_apx
    d15 = rl_asym(r_bizzi_xgb2, alpha) - z_apx
    d16 = rl_asym(r_tabm_pwl, alpha) - z_apx
    d17 = rl_asym(r_bizzi_glm, alpha) - rl_asym(r_bizzi_xgb2, alpha)
    d18 = rl_asym(r_tabm_pwl, alpha) - rl_asym(r_bizzi_lgb4, alpha)
    d19 = rl_asym(r_lgb_l2, alpha) - rl_asym(r_l4, alpha)
    d20 = rl_asym(r_weni_tabm_bpe, alpha) - rl_asym(r_tabm_pwl, alpha)
    d21 = rl_asym(r_ebm_dig, alpha) - z_apx
    d22 = rl_asym(r_realmlp_dig, alpha) - z_apx

    d23_raw = d17 * d18
    d23 = d23_raw / (np.std(d23_raw) + 1e-7)

    d24_raw = d18 * d19
    d24 = d24_raw / (np.std(d24_raw) + 1e-7)

    d25 = rl_asym(r_realmlp_rawdig, alpha) - z_apx
    d26 = rl_asym(r_tabpfn, alpha) - z_apx

    d27_raw = d1 * d26
    d27 = d27_raw / (np.std(d27_raw) + 1e-7)

    d28_raw = d2 * d25
    d28 = d28_raw / (np.std(d28_raw) + 1e-7)

    d29 = rl_asym(r_my_cnt, alpha) - z_apx

    d30_raw = d20 * d21
    d30 = d30_raw / (np.std(d30_raw) + 1e-7)

    d31_raw = d3 * d26
    d31 = d31_raw / (np.std(d31_raw) + 1e-7)

    d32_raw = d5 * d21
    d32 = d32_raw / (np.std(d32_raw) + 1e-7)

    d33_raw = d26 * d2
    d33 = d33_raw / (np.std(d33_raw) + 1e-7)

    d34_raw = np.tanh(d1) * d26
    d34 = d34_raw / (np.std(d34_raw) + 1e-7)

    d35_raw = np.maximum(0, d27) - np.maximum(0, -d28)
    d35 = d35_raw / (np.std(d35_raw) + 1e-7)

    d_xgb = rl_asym(r_xgb, alpha) - z_apx
    d36 = d_xgb / (np.std(d_xgb) + 1e-7)

    d_lm = rl_asym(r_lm, alpha) - z_apx
    d37 = d_lm / (np.std(d_lm) + 1e-7)

    d38_raw = d_lm * d1
    d38 = d38_raw / (np.std(d38_raw) + 1e-7)

    d_dk = rl_asym(r_dk, alpha) - z_apx
    d39_raw = d_dk * d26
    d39 = d39_raw / (np.std(d39_raw) + 1e-7)

    d40 = d_dk / (np.std(d_dk) + 1e-7)

    d_cal = rl_asym(r_cal, alpha) - z_apx
    d41 = d_cal / (np.std(d_cal) + 1e-7)

    d42_raw = d_cal * d26
    d42 = d42_raw / (np.std(d42_raw) + 1e-7)

    d43_raw = d_tanh_dist_norm * d37
    d43 = d43_raw / (np.std(d43_raw) + 1e-7)

    d44_raw = d_lm * d26
    d44 = d44_raw / (np.std(d44_raw) + 1e-7)

    d45 = d_tanh_dist_norm

    d = [
        d1, d2, d3, d4, d5, d6, d7, d8, d9, d10,
        d11, d12, d13, d14, d15, d16, d17, d18, d19, d20,
        d21, d22, d23, d24, d25, d26, d27, d28, d29, d30,
        d31, d32, d33, d34, d35,
        d36, d37, d38, d39, d40,
        d41, d42, d43, d44, d45
    ]
    assert len(d) == 45, f"Expected 45 basis dimensions, got {len(d)}"

    delta_base = sum(w23[i] * d[i] for i in range(45))
    gate_base = 1.0 / (1.0 + np.exp(-k * (r_apex - r0)))
    z_base = z_apx + gate_base * delta_base
    cal_base = apply_manifold(z_base, zall21_mask)
    base_auc = roc_auc_score(y, cal_base)
    print(f"Verified 45D V23 Baseline CV: {base_auc:.6f} (Expected: {base_auc_target:.6f})", flush=True)

    # CANDIDATE POOL FOR V24
    print("\nPreparing candidate vectors for V24...", flush=True)

    # 1. RealMLP All-Categorical Embeddings
    oof_rmlp_allcat = np.load(BANK_DIR / "oof_realmlp_allcat.npy")
    z_rmlp_allcat = rl_asym((rankdata(oof_rmlp_allcat) - 0.5) / n_train, alpha)
    d_rmlp_allcat = z_rmlp_allcat - z_apx
    d_rmlp_allcat = d_rmlp_allcat / np.std(d_rmlp_allcat)

    # 2. LM-7 GPT-2 5-Fold Language Model
    oof_lm7 = np.load(EXT_DIR / "lm7_oof_5fold.npy")
    z_lm7 = rl_asym((rankdata(oof_lm7) - 0.5) / n_train, alpha)
    d_lm7 = z_lm7 - z_apx
    d_lm7 = d_lm7 / np.std(d_lm7)

    # 3. MegaYak GPT-2 Language Model
    oof_megalm = np.load(EXT_DIR / "megalm_oof_sha181c.npy")
    z_megalm = rl_asym((rankdata(oof_megalm) - 0.5) / n_train, alpha)
    d_megalm = z_megalm - z_apx
    d_megalm = d_megalm / np.std(d_megalm)

    # 4. EBM Digit-Lead Bagged
    oof_ebm_dl = np.load(BANK_DIR / "oof_ebm_diglead_bag.npy")
    z_ebm_dl = rl_asym((rankdata(oof_ebm_dl) - 0.5) / n_train, alpha)
    d_ebm_dl = z_ebm_dl - z_apx
    d_ebm_dl = d_ebm_dl / np.std(d_ebm_dl)

    # 5. XGBoost Depth-2 Target-Encoded
    oof_xgb_te = np.load(BANK_DIR / "oof_xgb_te_d2.npy")
    z_xgb_te = rl_asym((rankdata(oof_xgb_te) - 0.5) / n_train, alpha)
    d_xgb_te = z_xgb_te - z_apx
    d_xgb_te = d_xgb_te / np.std(d_xgb_te)

    # 6. GLM Digit-Lead Bagged
    oof_glm_dl = np.load(BANK_DIR / "oof_glm_dl_s50_bag.npy")
    z_glm_dl = rl_asym((rankdata(oof_glm_dl) - 0.5) / n_train, alpha)
    d_glm_dl = z_glm_dl - z_apx
    d_glm_dl = d_glm_dl / np.std(d_glm_dl)

    # 7. LightGBM Digit-Lead Bagged 5
    oof_lgb_bag5 = np.load(BANK_DIR / "oof_lgb_diglead_bag5.npy")
    z_lgb_bag5 = rl_asym((rankdata(oof_lgb_bag5) - 0.5) / n_train, alpha)
    d_lgb_bag5 = z_lgb_bag5 - z_apx
    d_lgb_bag5 = d_lgb_bag5 / np.std(d_lgb_bag5)

    # 8. Interaction: LM-7 x TabM First-Party
    d_inter_lm7_tabm = d_lm7 * d1
    d_inter_lm7_tabm = d_inter_lm7_tabm / np.std(d_inter_lm7_tabm)

    # 9. Interaction: LM-7 x TabPFN V4 LGB
    d_inter_lm7_tabpfn = d_lm7 * d26
    d_inter_lm7_tabpfn = d_inter_lm7_tabpfn / np.std(d_inter_lm7_tabpfn)

    # 10. Interaction: RealMLP All-Cat x TabM
    d_inter_rmlp_tabm = d_rmlp_allcat * d1
    d_inter_rmlp_tabm = d_inter_rmlp_tabm / np.std(d_inter_rmlp_tabm)

    # 11. Interaction: Support Distance x LM-7
    d_inter_dist_lm7 = d_tanh_dist_norm * d_lm7
    d_inter_dist_lm7 = d_inter_dist_lm7 / np.std(d_inter_dist_lm7)

    # 12. Interaction: Support Distance x RealMLP All-Cat
    d_inter_dist_rmlp = d_tanh_dist_norm * d_rmlp_allcat
    d_inter_dist_rmlp = d_inter_dist_rmlp / np.std(d_inter_dist_rmlp)

    # 13. Interaction: LM-7 x RealMLP All-Cat
    d_inter_lm7_rmlp = d_lm7 * d_rmlp_allcat
    d_inter_lm7_rmlp = d_inter_lm7_rmlp / np.std(d_inter_lm7_rmlp)

    candidates = {
        "RealMLP_AllCat_vs_Apex": d_rmlp_allcat,
        "LM7_GPT2_vs_Apex": d_lm7,
        "MegaYak_LM_vs_Apex": d_megalm,
        "EBM_DigLead_vs_Apex": d_ebm_dl,
        "XGB_TE_d2_vs_Apex": d_xgb_te,
        "GLM_DL_Bag_vs_Apex": d_glm_dl,
        "LGB_DigLead_Bag5_vs_Apex": d_lgb_bag5,
        "Interaction_LM7_x_TabM": d_inter_lm7_tabm,
        "Interaction_LM7_x_TabPFN": d_inter_lm7_tabpfn,
        "Interaction_RealMLP_x_TabM": d_inter_rmlp_tabm,
        "Interaction_SupportDist_x_LM7": d_inter_dist_lm7,
        "Interaction_SupportDist_x_RealMLP": d_inter_dist_rmlp,
        "Interaction_LM7_x_RealMLP": d_inter_lm7_rmlp,
    }

    test_weights = [-0.15, -0.10, -0.05, -0.02, 0.02, 0.05, 0.10, 0.15]
    results = {}

    print("\nEvaluating candidates across directional perturbation spectrum...", flush=True)
    for c_name, c_vec in candidates.items():
        best_c_auc = -1.0
        best_c_w = 0.0
        for w_c in test_weights:
            delta_test = delta_base + w_c * c_vec
            z_cand = z_apx + gate_base * delta_test
            cal_cand = apply_manifold(z_cand, zall21_mask)
            cand_auc = roc_auc_score(y, cal_cand)
            if cand_auc > best_c_auc:
                best_c_auc = cand_auc
                best_c_w = w_c
        lift_pts = (best_c_auc - base_auc) * 1e5
        results[c_name] = {
            "best_auc": best_c_auc,
            "best_w": best_c_w,
            "lift_pts": lift_pts
        }
        status = "🟢 LIFT" if lift_pts > 0.05 else ("⚪️ NEUTRAL" if lift_pts >= -0.05 else "🔴 DROP")
        print(f"  {status} | {c_name:35s}: Best w={best_c_w:+5.2f} -> CV: {best_c_auc:.6f} ({lift_pts:+.2f} pts)", flush=True)

    sorted_results = sorted(results.items(), key=lambda x: x[1]["lift_pts"], reverse=True)
    print("\n" + "=" * 80, flush=True)
    print("🏆 FINAL RANKED CANDIDATE SUMMARY FOR SHIELD V24:", flush=True)
    for name, r in sorted_results:
        print(f"  {name:35s}: Best w={r['best_w']:+5.2f} | AUC={r['best_auc']:.6f} | Lift={r['lift_pts']:+.2f} pts")

    out_json = EXP_DIR / "v24_screening_results.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved screening results to {out_json}", flush=True)
    print(f"Total screening time: {time.time()-t0:.1f}s")
    print("=" * 80, flush=True)

if __name__ == "__main__":
    main()
