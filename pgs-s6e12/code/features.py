#!/usr/bin/env python3
"""
Shared, strictly leak-free feature engineering utilities for Playground Series S6E12
(Predicting Employee Attrition).
"""

from pathlib import Path
import numpy as np
import pandas as pd


def resolve_competition_paths():
    """Detect Kaggle server vs. local workspace paths."""
    kaggle_inputs = [
        Path("/kaggle/input/playground-series-s6e12"),
        Path("/kaggle/input/competitions/playground-series-s6e12"),
    ]
    for candidate in kaggle_inputs:
        if (candidate / "train.csv").exists():
            work_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
            return candidate, work_dir / "oof_preds", work_dir, True

    root_dir = Path(__file__).resolve().parents[1]
    return root_dir / "dataset", root_dir / "oof_preds", root_dir / "submission", False


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic, row-wise HR/attrition domain features without target leakage."""
    out = df.copy()

    uses_ai = out["uses_ai_tools_at_work"].astype(np.int8)
    is_remote = (out["work_mode"] == "Remote").astype(np.int8)
    is_onsite = (out["work_mode"] == "Onsite").astype(np.int8)
    is_hybrid = (out["work_mode"] == "Hybrid").astype(np.int8)

    # Core psychological & workload tension features
    out["burnout_minus_engage"] = out["burnout_score"] - out["engagement_score"]
    out["burnout_div_engage"] = out["burnout_score"] / (out["engagement_score"] + 0.5)
    out["burnout_x_engage_gap"] = out["burnout_score"] * (10.0 - out["engagement_score"])
    out["overtime_x_burnout"] = out["overtime_hours_per_week"] * out["burnout_score"]
    out["overtime_div_wlb"] = out["overtime_hours_per_week"] / (out["work_life_balance_score"] + 0.5)
    out["wellbeing_index"] = (
        out["engagement_score"]
        + out["manager_support_score"]
        + out["work_life_balance_score"]
        - out["burnout_score"]
    )
    out["support_x_engage"] = out["manager_support_score"] * out["engagement_score"]
    out["support_minus_burnout"] = out["manager_support_score"] - out["burnout_score"]

    # Compensation & career progression features
    out["income_per_level"] = out["monthly_income"] / out["job_level"]
    out["log_monthly_income"] = np.log1p(out["monthly_income"])
    out["hike_x_perf"] = out["salary_hike_pct"] * out["performance_rating"]
    out["hike_per_review"] = out["salary_hike_pct"] / (out["last_review_score"] + 0.5)
    out["promo_stagnation_ratio"] = out["years_since_promotion"] / (out["years_at_company"] + 0.5)
    out["tenure_ratio"] = out["years_at_company"] / (out["total_working_years"] + 0.5)
    out["career_start_age"] = out["age"] - out["total_working_years"]
    out["years_per_prior_company"] = out["total_working_years"] / (out["num_prior_companies"] + 1.0)
    out["stock_x_level"] = out["stock_option_level"] * out["job_level"]

    # Work mode, commute, and weekly time burden
    out["is_remote_zero_commute"] = ((out["work_mode"] == "Remote") & (out["commute_minutes"] == 0)).astype(np.int8)
    out["effective_commute"] = out["commute_minutes"] * (1 - is_remote)
    out["onsite_commute"] = out["commute_minutes"] * is_onsite
    out["hybrid_commute"] = out["commute_minutes"] * is_hybrid
    out["weekly_burden_hours"] = 40.0 + out["overtime_hours_per_week"] + out["effective_commute"] * (5.0 / 60.0)

    # AI risk interactions
    out["ai_fear_unequipped"] = out["perceived_ai_job_risk"] * (1 - uses_ai)
    out["ai_fear_x_uses"] = out["perceived_ai_job_risk"] * uses_ai

    # Synthetic consistency anomalies
    out["anomaly_tenure_gt_total"] = (out["years_at_company"] > out["total_working_years"]).astype(np.int8)
    out["anomaly_promo_gt_tenure"] = (out["years_since_promotion"] > out["years_at_company"]).astype(np.int8)

    # Key 2-way categorical interaction strings
    out["work_mode__job_role"] = out["work_mode"].astype(str) + "__" + out["job_role"].astype(str)
    out["work_mode__marital"] = out["work_mode"].astype(str) + "__" + out["marital_status"].astype(str)
    out["level__work_mode"] = out["job_level"].astype(str) + "__" + out["work_mode"].astype(str)
    out["dept__work_mode"] = out["department"].astype(str) + "__" + out["work_mode"].astype(str)

    return out


def add_group_relative_features(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """
    Add unsupervised group-relative z-scores and centered features across train+test
    (no target information used).
    """
    n_tr = len(train_df)
    comb = pd.concat([train_df, test_df], axis=0, ignore_index=True)

    group_specs = [
        (["job_role", "job_level"], ["monthly_income", "salary_hike_pct"]),
        (["department", "work_mode"], ["burnout_score", "engagement_score", "overtime_hours_per_week"]),
        (["job_role"], ["monthly_income", "years_since_promotion"]),
    ]

    new_cols = {}
    for g_cols, val_cols in group_specs:
        g_name = "_".join(g_cols)
        grouped = comb.groupby(g_cols, observed=False)
        for vc in val_cols:
            grp_mean = grouped[vc].transform("mean")
            grp_std = grouped[vc].transform("std").fillna(1.0).clip(lower=1e-4)
            new_cols[f"{vc}_diff_{g_name}"] = (comb[vc] - grp_mean).astype(np.float32)
            new_cols[f"{vc}_z_{g_name}"] = ((comb[vc] - grp_mean) / grp_std).astype(np.float32)

    # Frequency encoding of categoricals
    for c in ["job_role", "work_mode__job_role", "department"]:
        vc_map = comb[c].value_counts()
        new_cols[f"{c}_freq"] = comb[c].map(vc_map).astype(np.float32)

    new_df = pd.DataFrame(new_cols, index=comb.index)
    tr_out = pd.concat([train_df.reset_index(drop=True), new_df.iloc[:n_tr].reset_index(drop=True)], axis=1)
    te_out = pd.concat([test_df.reset_index(drop=True), new_df.iloc[n_tr:].reset_index(drop=True)], axis=1)
    return tr_out, te_out


def compute_fold_target_encoding(
    tr_series: pd.Series,
    tr_y: np.ndarray,
    va_series: pd.Series,
    te_series: pd.Series,
    smoothing: float = 20.0,
):
    """Compute Laplace-smoothed target encoding strictly on training fold indices."""
    prior = float(tr_y.mean())
    df_tmp = pd.DataFrame({"key": tr_series.astype(str).values, "y": tr_y})
    stats = df_tmp.groupby("key")["y"].agg(["count", "sum"])
    te_map = (stats["sum"] + smoothing * prior) / (stats["count"] + smoothing)

    va_enc = va_series.astype(str).map(te_map).fillna(prior).values.astype(np.float32)
    te_enc = te_series.astype(str).map(te_map).fillna(prior).values.astype(np.float32)
    return va_enc, te_enc
