#!/usr/bin/env python3
"""
Generate Sovereign Shield V20 & Sovereign Dual-Shield Apex V20 under
Gold-Standard ZALL_21+Z3 Manifold (34,136 test accounts).
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "dataset"
SUB_DIR = ROOT_DIR / "submission"
EXP_DIR = ROOT_DIR / "code/experiments"

import sys
sys.path.append(str(ROOT_DIR / "code/hybrid_blend"))
from generate_cv953148_shield_v19 import compute_zall_21_z3, get_clean, apply_rank_preserving_manifold, rl_asym_fixed

def main():
    print("Generating V20 candidates under Gold-Standard ZALL_21+Z3 Manifold...")
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    n_test = len(test)

    # Compute ZALL_21 on test
    clean_te = get_clean(test)
    zall21_te = compute_zall_21_z3(test, clean_te)
    print(f"ZALL_21+Z3 Test Coverage: {zall21_te.sum():,} ({zall21_te.mean():.2%})")

    # Load parameters
    with open(EXP_DIR / "shield_v20_params.json") as f:
        p = json.load(f)
    alpha = p["alpha"]

    # 1. Calibrate Shield V20 with ZALL_21
    # Read uncalibrated raw shield v20 rank (strip previous manifold)
    raw_shield20 = pd.read_csv(SUB_DIR / "sovereign_cv953216_shield_v20_submission.csv")["is_fraud"].values
    sub_shield20_zall21 = apply_rank_preserving_manifold(raw_shield20, zall21_te)
    
    out_shield = SUB_DIR / "sovereign_cv953216_shield_v20_zall21_submission.csv"
    pd.DataFrame({"id": sample_sub["id"].values, "is_fraud": sub_shield20_zall21}).to_csv(out_shield, index=False)
    print(f"✅ Saved Shield V20 (ZALL_21): {out_shield}")

    # 2. Calibrate Apex V20 with ZALL_21
    raw_apex20 = pd.read_csv(SUB_DIR / "sovereign_step_ab_riskband_zall22_pseudo_apex_v20_submission.csv")["is_fraud"].values
    sub_apex20_zall21 = apply_rank_preserving_manifold(raw_apex20, zall21_te)
    out_apex = SUB_DIR / "sovereign_step_ab_riskband_zall21_pseudo_apex_v20_submission.csv"
    pd.DataFrame({"id": sample_sub["id"].values, "is_fraud": sub_apex20_zall21}).to_csv(out_apex, index=False)
    print(f"✅ Saved Apex V20 (ZALL_21): {out_apex}")

    # 3. Dual-Shield Apex V20 with ZALL_21
    w_shield = 0.05
    z_apex = rl_asym_fixed(sub_apex20_zall21, alpha)
    z_shield = rl_asym_fixed(sub_shield20_zall21, alpha)
    z_dual = (1.0 - w_shield) * z_apex + w_shield * z_shield
    sub_dual20_zall21 = apply_rank_preserving_manifold(z_dual, zall21_te)
    out_dual = SUB_DIR / "sovereign_power_scaled_quad_apex_v20_zall21_submission.csv"
    pd.DataFrame({"id": sample_sub["id"].values, "is_fraud": sub_dual20_zall21}).to_csv(out_dual, index=False)
    print(f"✅ Saved Dual-Shield Apex V20 (ZALL_21): {out_dual}")

if __name__ == "__main__":
    main()
