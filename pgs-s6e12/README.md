# Predicting Employee Attrition

> On Kaggle: [Playground Series Season 6 Episode 12](https://www.kaggle.com/competitions/playground-series-s6e12/overview)

Welcome to Episode 12 of the 2026 Kaggle Playground Series! In this competition, the goal is to predict the probability of **employee attrition** (`attrition`) from synthetic tabular HR and employee records.

The dataset is synthetically generated from patterns inspired by the [*Employee Attrition & HR Analytics 2026 Dataset*](https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026).

---

## 📋 Competition Overview

- **Evaluation Metric:** **ROC-AUC** (Area Under the Receiver Operating Characteristic Curve)
- **Target:** `attrition` (`Yes`/`No` in `train.csv` → probability `[0, 1]`, positive rate **17.7918%**: `124,487` Yes / `575,202` No)
- **Timeline:** Dec 1, 2026 → **Dec 31, 2026 (23:59 UTC)**
- **Submission Limit:** **5 submissions/day**, up to **2 final selections** (max team size: 3)
- **Dataset Shapes:**
  - `train.csv`: `699,689` rows × `29` cols (`0` missing values, `0` duplicate feature rows)
  - `test.csv`: `299,867` rows × `28` cols (`0` missing values, `0` unseen categories)
  - `20` numeric/ordinal features + `7` categorical/boolean features

---

## 🔬 EDA & Validation Highlights

- **Adversarial Validation (5-Fold LightGBM Train vs. Test):** Pooled ROC-AUC = **`0.50050`** (Mean Fold: `0.50055 ± 0.00084`) — train and test are i.i.d. with zero covariate shift.
- **Validation Protocol:** Fixed `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` shared across all models so every OOF array aligns identically.
- **Top Univariate Predictors (ROC-AUC):**
  - `engagement_score`: **`0.7785`** (-)
  - `burnout_score`: **`0.7784`** (+)
  - `manager_support_score`: **`0.7136`** (-)
  - `work_life_balance_score`: **`0.6812`** (-)
  - `overtime_hours_per_week`: **`0.6643`** (+)
  - `performance_rating`: **`0.6245`** (-)
  - `salary_hike_pct`: **`0.6227`** (-)
  - `work_mode`: `Onsite` (**23.79%**) vs. `Hybrid` (**17.11%**) vs. `Remote` (**11.26%**)
- **Synthetic Consistency Anomalies (Feature Engineering Leads):**
  - `years_at_company > total_working_years`: `2,065` train rows
  - `years_since_promotion > years_at_company`: `876` train rows
  - `age - total_working_years < 16`: `51` train rows (min `0.00`)

---

## 🛡️ S6E12 Strategy & Guardrails (Informed by S6E11 Post-Mortem)

Applying the lessons from [private_lb_shakeup_postmortem.md](../learnings/pgs-s6e11/private_lb_shakeup_postmortem.md) and tracking ongoing S6E12 findings in [day1_learnings_and_playbook.md](../learnings/pgs-s6e12/day1_learnings_and_playbook.md):

1. **Strict Nested-CV Discipline:** All target encodings, spline/binning transforms, feature selection, and meta-learners are fit strictly inside CV folds.
2. **No Full-Train Hard Rank Clamping:** Zero-target subgroup masks mined on full `train` labels are permanently banned; any structural signal goes in as a feature or soft regularized prior.
3. **Exploit the Linear + Interaction Structure:** Logistic Regression already achieves **`0.831049`** OOF AUC vs. LightGBM **`0.835521`** (`+0.00447`), indicating a strong smooth additive core. Prioritize:
   - **GLM / Ridge / Spline-GAM Residual Boosting** (`init_score` / `base_margin` so GBDTs learn pure non-linear interactions)
   - **Shallow & Regularized GBDT Diversity** (LightGBM, XGBoost, CatBoost with varying depths & categorical encodings)
   - **Domain & Anomaly Features** (tenure ratios, career-start age, compensation-per-level, burnout-engagement tension, work-mode × commute interactions, original dataset priors if beneficial on CV)
   - **Diverse Non-Tree Models** (Regularized Neural / MLP / TabM / ResNet on Kaggle GPU + Linear/GAM)
4. **Regularized Stacking & Independent Final Selection:** Use strongly regularized logit/probability meta-stackers (validated via nested CV) and reserve at least one final selection for our purest, un-post-processed nested-CV ensemble.

---

## 🏆 Leaderboard & Experiments

| Model / Pipeline | Code | 5-Fold OOF ROC-AUC | Mean Fold AUC | PR-AUC | LogLoss | Public LB | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Nested Ridge Meta-Stack v1 (7 Models)** | [`nested_stack.py`](./code/ensemble/nested_stack.py) | **`0.836427`** | — | — | **`0.350305`** | **`0.83760`** | Strictly nested 5-fold Ridge LR (`C=1.0`, identical `0.836427` across `C=0.05..1.0`) in logit space; `+90.6 bps` CV / `+59 bps` LB over baseline (Ref `59199993`). |
| **Nested Simplex Blend (LogLoss)** | [`nested_stack.py`](./code/ensemble/nested_stack.py) | **`0.836394`** | — | — | `0.350328` | — | Non-negative simplex weights (`0.515 res_xgb2 + 0.251 res_xgb3 + 0.151 std_lgb7 + 0.082 baseline_lgb`). |
| **Equal Logit Blend (Top 4 GBDTs)** | [`nested_stack.py`](./code/ensemble/nested_stack.py) | **`0.836383`** | — | — | `0.350338` | — | Simple average of `res_lgb4 + res_xgb3 + res_xgb2 + std_lgb7`. |
| **Residual XGBoost (`max_depth=2`)** | [`train_residual_gbdt.py`](./code/residual_gbdt/train_residual_gbdt.py) | **`0.836331`** | `0.836334 ± 0.000618` | **`0.543145`** | **`0.350379`** | — | `base_margin` from 3-fold inner nested Spline-GAM (`AvgIter=2878`); best single model so far. |
| **Residual XGBoost (`max_depth=3`)** | [`train_residual_gbdt.py`](./code/residual_gbdt/train_residual_gbdt.py) | **`0.836293`** | `0.836295 ± 0.000602` | `0.542977` | `0.350422` | — | `base_margin` from nested Spline-GAM (`AvgIter=1977`). |
| **Residual LightGBM (`num_leaves=4`)** | [`train_residual_gbdt.py`](./code/residual_gbdt/train_residual_gbdt.py) | **`0.836244`** | `0.836248 ± 0.000603` | `0.542987` | `0.350455` | — | `init_score` from nested Spline-GAM + `cat_smooth=50`, `min_data_per_group=500` (`AvgIter=2662`). |
| **Standalone Regularized LGBM (`leaves=7`)** | [`train_residual_gbdt.py`](./code/residual_gbdt/train_residual_gbdt.py) | **`0.835969`** | `0.835974 ± 0.000536` | `0.542206` | `0.350720` | — | Shallow trees + `cat_smooth=50` prevents `job_role` overfitting (`+44.8 bps` vs baseline). |
| **Sanity Blend (90% LGB + 10% LR)** | [`baseline.py`](./code/baseline/baseline.py) | **`0.835580`** | — | — | — | — | Confirms linear + tree complementarity right out of the box. |
| **LightGBM Baseline (Raw 27 Features)** | [`baseline.py`](./code/baseline/baseline.py) | **`0.835521`** | `0.835529 ± 0.000499` | `0.541180` | `0.351128` | **`0.83701`** | `num_leaves=31`, early stopping (`AvgIter=400`), Ref `59193024` (`baseline_lgb_submission.csv`). |
| **Sparse 1D Spline-GAM (Nested Stage 1)** | [`train_spline_gam.py`](./code/spline_gam/train_spline_gam.py) | **`0.833026`** | `0.833027 ± 0.000585` | `0.536665` | `0.353162` | — | Cubic B-splines (`n_knots=8`, `newton-cholesky`) + 3-fold inner nested OOF margins (`+197.7 bps` over LR). |
| **Logistic Regression Baseline** | [`baseline.py`](./code/baseline/baseline.py) | **`0.831049`** | `0.831050 ± 0.000402` | `0.531608` | `0.355552` | — | `StandardScaler` + `OneHotEncoder` inside each fold; strong linear backbone. |

### Key Empirical Ablation Findings (Fold 0)
- **Preventing Feature Dilution & Categorical Overfitting:** Adding 40+ engineered ratios + high-cardinality pair categoricals dropped Fold 0 AUC (`0.835730` → `0.834422`), and even 8 clean ratios hurt (`0.835840` → `0.835703`). By contrast, smoothing `job_role` splits (`cat_smooth=50, min_data_per_group=500`) and reducing `num_leaves` (`31 → 15 → 7`) lifted Fold 0 from `0.835464` → `0.836061`.
- **Spline-GAM Residual Boosting Sweet Spot:** Offloading smooth 1D curves into `Spline-GAM` (`0.833026`) lets shallow interaction trees (`num_leaves=4` / `max_depth=2..3`) focus purely on 2-way/3-way thresholds (`0.836331` single-model OOF AUC).
- **`max_bin` vs. Original Data:** `max_bin=512/1024` (`0.836388`/`0.836424`) gave no lift over `255` (`0.836425`), whereas appending the 5k-row `employee_attrition_hr_2026.csv` lifted `Std LGBM7` Fold 0 (`0.835982` → **`0.836027`**).

### Kaggle GPU Experiment Notebooks (Ready to Push)
- [`code/tabm_realmlp_gpu/`](./code/tabm_realmlp_gpu/) (`model.ipynb` + `kernel-metadata.json`): 5-Fold `TabM_D_Classifier` (`tabm_k=32`) + `RealMLP_TD_Classifier` on GPU.
- [`code/catboost_gpu/`](./code/catboost_gpu/) (`model.ipynb` + `kernel-metadata.json`): 5-Fold nested `Spline-GAM` + GPU Residual CatBoost (`depth=4, 5`) + Standalone CatBoost (`depth=6`).
