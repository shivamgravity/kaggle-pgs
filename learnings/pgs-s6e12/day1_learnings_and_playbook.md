# PGS-S6E12 — Learnings Log

- **Setup:** `699,689` train / `299,867` test (`17.79%` positive, `0` nulls), Adversarial AUC = **`0.50050`** (i.i.d.), fixed `StratifiedKFold(5, shuffle=True, random_state=42)`.
- **Current Best:** Nested Ridge Stack v1 = **`0.836427` OOF AUC** (`0.350305` LogLoss) / **`0.83760` Public LB** (vs. baseline `0.835521` CV / `0.83701` LB).

## Key Findings So Far
1. **Smooth Core + Order-2/3 Interactions:** `LR` (`0.831049`) → `1D Spline-GAM` (`0.833026`) → shallow residual GBDTs on GAM log-odds (`res_xgb2` **`0.836331`**, `res_xgb3` `0.836293`, `res_lgb4` `0.836244`). Depth-2/3 (`num_leaves=4`) beats deeper trees (`leaves=7, 15, 31`) and `leaves=3`.
2. **Feature Dilution Confirmed:** Adding 40+ ratios/pair categoricals dropped Fold 0 (`0.835730 → 0.834422`), and even 8 clean ratios hurt (`0.835840 → 0.835703`). Smoothing `job_role` (`cat_smooth=50, min_data_per_group=500`) + shallow leaves lifted raw LGBM Fold 0 (`0.835464 → 0.836061`).
3. **Clean Stacking & Memory:** Use 3-fold inner nested GAM margins (zero leakage), prefer non-negative `Nested Simplex` (`0.836394`) / strong Ridge (`C <= 0.05`), and use `SplineTransformer(..., sparse_output=True)` to fit in 5.9 GB RAM.

## Next Queue
- `max_bin=512/1024` on residual trees
- Kaggle GPU Neural diversity (`TabM` / `RealMLP` / `ResNet`) + `CatBoost`
- CV-gated test of `employee_attrition_hr_2026.csv` (`5,000` rows) & pairwise `Spline-GAM`
