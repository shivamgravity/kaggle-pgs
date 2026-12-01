#!/usr/bin/env python3
"""
Exploratory Data Analysis & Adversarial Validation for Playground Series S6E12
(Predicting Employee Attrition).
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "dataset"


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

    print("=" * 80)
    print("PGS-S6E12: PREDICTING EMPLOYEE ATTRITION — EDA & ADVERSARIAL VALIDATION")
    print("=" * 80)
    print(f"Train shape: {train.shape} | Test shape: {test.shape} | Sample sub: {sub.shape}")
    print(f"Train ID range: [{train['id'].min()}, {train['id'].max()}]")
    print(f"Test  ID range: [{test['id'].min()}, {test['id'].max()}]")

    # Target analysis
    y = (train["attrition"] == "Yes").astype(int)
    print(f"\nTarget distribution ('attrition'):")
    print(train["attrition"].value_counts(dropna=False))
    print(f"Positive rate (Yes=1): {y.mean():.6f} ({y.sum():,} / {len(y):,})")

    # Missing & duplicates
    tr_nulls = train.isnull().sum()
    te_nulls = test.isnull().sum()
    print(f"\nMissing values — Train total: {tr_nulls.sum()}, Test total: {te_nulls.sum()}")
    if tr_nulls.sum() > 0 or te_nulls.sum() > 0:
        print(pd.DataFrame({"train_null": tr_nulls, "test_null": te_nulls}).query("train_null > 0 or test_null > 0"))

    feat_cols = [c for c in test.columns if c != "id"]
    print(f"Feature count: {len(feat_cols)}")
    print(f"Duplicate feature rows — Train: {train[feat_cols].duplicated().sum()}, Test: {test[feat_cols].duplicated().sum()}")

    num_cols = [c for c in feat_cols if pd.api.types.is_numeric_dtype(train[c]) and not pd.api.types.is_bool_dtype(train[c])]
    cat_cols = [c for c in feat_cols if c not in num_cols]
    print(f"Numeric/Ordinal cols ({len(num_cols)}): {num_cols}")
    print(f"Categorical/Bool cols ({len(cat_cols)}): {cat_cols}")

    print("\n--- Numeric Features Summary & Univariate ROC-AUC ---")
    for c in num_cols:
        s = train[c]
        auc = roc_auc_score(y, s)
        auc_dir = auc if auc >= 0.5 else 1.0 - auc
        sign = "+" if auc >= 0.5 else "-"
        print(
            f"  {c:30s} | nuniq={s.nunique():6d} | min={s.min():8.2f} | med={s.median():8.2f} | "
            f"max={s.max():8.2f} | mean={s.mean():8.2f} | uni_AUC={auc_dir:.4f} ({sign})"
        )

    print("\n--- Categorical/Bool Features Summary & Target Rates ---")
    for c in cat_cols:
        tr_vals = set(train[c].astype(str).unique())
        te_vals = set(test[c].astype(str).unique())
        unseen = te_vals - tr_vals
        grp = train.assign(_y=y).groupby(c, dropna=False)["_y"].agg(["count", "mean"]).sort_values("mean", ascending=False)
        print(f"\n  [{c}] nuniq_tr={len(tr_vals)}, nuniq_te={len(te_vals)}, unseen_in_test={len(unseen)}")
        for k, row in grp.head(12).iterrows():
            print(f"    {str(k):28s}: n={int(row['count']):7,d} ({row['count']/len(train)*100:5.2f}%) | attrition={row['mean']*100:5.2f}%")

    # Domain consistency checks
    print("\n--- Domain Relationship Checks ---")
    print(f"  years_at_company > total_working_years : {(train['years_at_company'] > train['total_working_years']).sum()}")
    print(f"  years_since_promotion > years_at_company: {(train['years_since_promotion'] > train['years_at_company']).sum()}")
    print(f"  age - total_working_years < 16          : {((train['age'] - train['total_working_years']) < 16).sum()}")
    print(f"  min(age - total_working_years)          : {(train['age'] - train['total_working_years']).min():.2f}")

    # Adversarial validation
    print("\n--- 5-Fold Adversarial Validation (Train vs Test) ---")
    adv_df = pd.concat([train[feat_cols], test[feat_cols]], axis=0, ignore_index=True)
    for c in cat_cols:
        adv_df[c] = adv_df[c].astype(str).astype("category")
    y_adv = np.concatenate([np.zeros(len(train), dtype=int), np.ones(len(test), dtype=int)])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_adv = np.zeros(len(adv_df))
    fold_aucs = []
    for fold, (tr_i, va_i) in enumerate(skf.split(adv_df, y_adv)):
        model = lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42 + fold,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(adv_df.iloc[tr_i], y_adv[tr_i])
        preds = model.predict_proba(adv_df.iloc[va_i])[:, 1]
        oof_adv[va_i] = preds
        f_auc = roc_auc_score(y_adv[va_i], preds)
        fold_aucs.append(f_auc)
    pooled_adv = roc_auc_score(y_adv, oof_adv)
    print(f"  Pooled Adversarial ROC-AUC: {pooled_adv:.5f} (Mean Fold: {np.mean(fold_aucs):.5f} +/- {np.std(fold_aucs):.5f})")


if __name__ == "__main__":
    main()
