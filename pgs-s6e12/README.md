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
| **Final Grand Champion M60 Cross-Family (`C=0.2`)** | [`build_final_champions.py`](./code/ensemble/build_final_champions.py) | **`0.837685`** | `3-seed: 0.837682` | — | **`0.349191`** | **`0.83871`** | **All-time CV best (Final Pick #1)!** `31` pure-own + CC0 GIRAFFE/Samet/`fusion_tok_res_xgb2`/`our10` + Apache-2.0 Georgy (`geo_gen_tf_d256_5seed_mean`/`d320`/`ebm_ga2m_30pairs`). Beats `M48` on **3/3 seeds** (`+0.000019..+0.000034`, `LL -0.000021..-0.000029`, **`max_sd=0.0326`**, Ref `60759266`). |
| **Master Cross-Family 48m Scaled Ridge (`C=0.05`)** | [`build_master_hybrid_stack.py`](./code/ensemble/build_master_hybrid_stack.py) | `0.837663` | `3-seed: 0.837656` | — | `0.349212` | **`0.83872`** | **Current verified LB peak (tied within 0.00001 noise)!** `Own 28m + CC0 GIRAFFE 14m + Samet GenTF 3m + our10 3m` (**`15/15` folds across `3/3` seeds** vs `Own+GIR`, Ref `60756079`, **`+156` ranks**!). |
| **Grand Cross-Family 68m Non-Negative (`w >= 0`)** | [`build_grand_ensemble.py`](./code/ensemble/build_grand_ensemble.py) | `0.837568` | — | — | `0.349283` | — | Pure positive-weight hedge (`w >= 0`, `l2=10`, `max_sd=0.0278`, zero negative coefficients). |
| **Final Pure-Own v2 31m Ridge (`C=0.02`)** | [`build_grand_ensemble.py`](./code/ensemble/build_grand_ensemble.py) | **`0.837239`** | — | — | **`0.349583`** | **`0.83861`** | **All-time #1 100% pure-own stack (Final Pick #2)!** Zero external OOFs: adds `glmb_own_xgb3/lgb4/te61` (`+0.000035` CV / **`+0.00007` LB** vs `p28`, **`max_sd=0.0180`**, Ref `60759270`). |
| **Final Pure-Own Zero-Orig v2 (`C=0.01`)** | [`build_grand_ensemble.py`](./code/ensemble/build_grand_ensemble.py) | **`0.837232`** | — | — | `0.349587` | — | 100% pure synthetic, zero `orig` rows, zero external OOFs (`+0.000037` vs `z26`). |
| **GenTF 39-Tok + Exact-TE Fusion XGB (`depth=2`)** | [`train_gentf_tokllr_fusion.py`](./code/staircase_pipeline/train_gentf_tokllr_fusion.py) | **`0.837235`** | `0.837239 ± 0.000512` | `0.545327` | **`0.349587`** | — | **All-time #1 single fusion model!** Samet CC0 39 per-token GenTF LLRs + our 13 inner-10F exact-token TEs + raw features (`5/5` folds over Stage-1 LR `0.837217`). |
| **GenTF 39-Tok + Exact-TE Fusion LGBM (`leaves=3`)** | [`train_gentf_tokllr_fusion.py`](./code/staircase_pipeline/train_gentf_tokllr_fusion.py) | `0.837230` | `0.837234 ± 0.000510` | **`0.545332`** | `0.349590` | — | Feature-level fusion sibling (`+0.000013` over Stage-1 LR). |
| **GLM-Boost Pure-Own XGBoost (`depth=3`, zero `orig`)** | [`train_glmboost_own.py`](./code/staircase_pipeline/train_glmboost_own.py) | **`0.836938`** | `0.836941 ± 0.000542` | **`0.544499`** | **`0.349868`** | — | **All-time #1 100% pure-own single model!** 61-key smoothed `logit(nested TE)` GLM `base_margin` (`gap=-0.00012`) + `XGB depth=3` (`+21.0 bps` vs `te_res_xgb3`!). |
| **GLM-Boost Pure-Own LightGBM (`leaves=4`, zero `orig`)** | [`train_glmboost_own.py`](./code/staircase_pipeline/train_glmboost_own.py) | **`0.836920`** | `0.836925 ± 0.000532` | `0.544425` | `0.349887` | — | **All-time #2 100% pure-own single model!** (`gap=+0.0019..+0.0034`, zero `orig` rows, zero external data). |
| **Final Pruned Ridge Stack (28 Models)** | [`build_final_pruned.py`](./code/ensemble/build_final_pruned.py) | `0.837204` | — | — | `0.349612` | **`0.83854`** | Pure-own baseline verified Dec 31 (Ref `60754995`, `C=0.01`, `sum\|w\|=1.96`, `max_sd=0.0176`). |
| **Final Pruned Zero-Orig Hedge (26 Models)** | [`build_final_pruned.py`](./code/ensemble/build_final_pruned.py) | `0.837195` | — | — | `0.349619` | **`0.83854`** | Pure synthetic (**zero `orig` rows**): verified Dec 31 (Ref `60754996`, `C=0.01`, `max_sd=0.0160`). |
| **Final Pruned Simplex Blend (28 Models)** | [`build_final_pruned.py`](./code/ensemble/build_final_pruned.py) | **`0.837084`** | — | — | `0.349722` | *Optional Dec 31* | Pure non-negative simplex (`sum\|w\|=1.00`, `max_sd=0.0324`). |
| **Nested Ridge Meta-Stack v11 (32 Models)** | [`build_stack_v11.py`](./code/ensemble/build_stack_v11.py) | `0.837198` | — | — | `0.349618` | **`0.83852`** | **Current verified LB best (tied)!** Adds pure-synthetic `te_res_xgb2/lgb3/cb4` (`C=0.01`, **`5/5` AUC vs `v10`**, `+0.000045` vs `v9`, `max_sd=0.0209`, Ref `60711022`). |
| **Zero-Orig 30m Hedge (`C=0.02`)** | [`build_stack_v11.py`](./code/ensemble/build_stack_v11.py) | **`0.837194`** | — | — | `0.349619` | *Queued Dec 31* | Pure synthetic (**zero `orig` rows**): **`+0.000064`** vs `zero_orig_25m` (`5/5` AUC vs `z27`, `max_sd=0.0232`). |
| **Nested Simplex Blend v11 (32 Models)** | [`build_stack_v11.py`](./code/ensemble/build_stack_v11.py) | **`0.837084`** | — | — | `0.349722` | — | Pure non-negative simplex (`exact_cb6=15.1%`, `te_res_cb4=14.6%`, `orig_te_xgb2=13.3%`, `max_sd=0.0322`). |
| **Nested Ridge Meta-Stack v10 (29 Models)** | [`build_stack_v10.py`](./code/ensemble/build_stack_v10.py) | `0.837176` | — | — | `0.349634` | — | Adds `te_res_cb2/3` (`C=0.01`, `4/5` AUC & LL vs `v9`, `max_sd=0.0202`). |
| **Zero-Orig 27m Hedge (`C=0.01`)** | [`build_stack_v10.py`](./code/ensemble/build_stack_v10.py) | `0.837164` | — | — | `0.349643` | — | Pure synthetic (`+0.000035` AUC vs `z25`, beats full `v9_27m`!). |
| **Nested Ridge Meta-Stack v12 (35 Models)** | [`build_stack_v12.py`](./code/ensemble/build_stack_v12.py) | `0.837197` | — | — | `0.349619` | — | Saturation confirmed (`-0.000001` vs `v11`, `r=0.999982`, `2/5` wins); keep `v11` champion. |
| **TE-Residual XGBoost (`depth=3`, pure syn)** | [`train_te_res_v2.py`](./code/staircase_pipeline/train_te_res_v2.py) | **`0.836728`** | `0.836733 ± 0.000487` | **`0.544063`** | **`0.350045`** | — | **All-time #1 single model!** `Spline-GAM` + 13 TE incl. `training_hours` (`F2=0.835972`, `gap=+0.0029..0.0057`, zero `orig`). |
| **TE-Residual LightGBM (`leaves=4`, pure syn)** | [`train_te_res_v2.py`](./code/staircase_pipeline/train_te_res_v2.py) | `0.836680` | `0.836685 ± 0.000510` | `0.543863` | `0.350099` | — | Strongest `leaves=4` LGBM (`gap=+0.0024..0.0054`, zero `orig`). |
| **TE-Residual CatBoost (`depth=5`, pure syn)** | [`train_te_res_v2.py`](./code/staircase_pipeline/train_te_res_v2.py) | `0.836574` | `0.836576 ± 0.000492` | `0.543417` | `0.350225` | — | Slightly deeper than optimal `cb4` (`0.836634`, `gap=+0.0051..0.0063`). |
| **TE-Residual XGBoost (`depth=2`, pure syn)** | [`train_te_res_xgb_lgb.py`](./code/staircase_pipeline/train_te_res_xgb_lgb.py) | `0.836718` | `0.836720 ± 0.000513` | `0.544055` | `0.350057` | — | All-time #2 single model! `Spline-GAM` margin + 13 inner-10F TE incl. `training_hours` (`gap=+0.0011..0.0040`, zero `orig`). |
| **TE-Residual LightGBM (`leaves=3`, pure syn)** | [`train_te_res_xgb_lgb.py`](./code/staircase_pipeline/train_te_res_xgb_lgb.py) | `0.836715` | `0.836718 ± 0.000555` | `0.543810` | `0.350085` | — | All-time #3 single model! `Spline-GAM` init + 13 inner-10F TE (`gap=+0.0022..0.0037`, zero `orig`). |
| **TE-Residual CatBoost (`depth=4`, pure syn)** | [`train_te_res_xgb_lgb.py`](./code/staircase_pipeline/train_te_res_xgb_lgb.py) | **`0.836634`** | `0.836637 ± 0.000488` | `0.543516` | `0.350178` | — | **All-time #1 CatBoost!** CPU one-hot + `Spline-GAM` + 13 TE (`gap=+0.0041..0.0056`, **`14.6%`** Simplex v11!). |
| **TE-Residual CatBoost (`depth=3`, pure syn)** | [`train_te_res_cb.py`](./code/staircase_pipeline/train_te_res_cb.py) | `0.836591` | `0.836594 ± 0.000519` | `0.543540` | `0.350200` | — | Oblivious `SymmetricTree depth=3`, zero `orig` (`gap=+0.0027..0.0038`, beats GPU `exact_cb4/6`!). |
| **TE-Residual CatBoost (`depth=2`, pure syn)** | [`train_te_res_cb.py`](./code/staircase_pipeline/train_te_res_cb.py) | `0.836462` | `0.836464 ± 0.000562` | `0.543423` | `0.350294` | — | Oblivious `SymmetricTree depth=2`, zero `orig` (`gap=+0.0017..0.0041`). |
| **Zero-Orig 25m Hedge (`C=0.005`)** | [`build_stack_v9.py`](./code/ensemble/build_stack_v9.py) | `0.837130` | — | — | `0.349668` | **`0.83852`** | **Current verified LB best!** Pure synthetic (**zero `orig` rows**): `+tabm_exact_gpu` + `allpair_mf_4k/600` (`max_sd=0.0223`, Ref `60702857`). |
| **Nested Ridge Meta-Stack v9 (27 Models)** | [`build_stack_v9.py`](./code/ensemble/build_stack_v9.py) | **`0.837153`** | — | — | **`0.349648`** | **`0.83851`** | **New CV best!** Adds `tabm_exact_gpu` + `allpair_mf_4k/600` (`C=0.02`, **`5/5` folds AUC & LL vs `v8`**, `max_sd=0.0257`, Ref `60702854`). |
| **Nested Simplex Blend v9 (27 Models)** | [`build_stack_v9.py`](./code/ensemble/build_stack_v9.py) | **`0.837048`** | — | — | `0.349749` | — | Pure non-negative simplex (`tabm_exact_gpu=7.0%`, `allpair_mf_600=6.5%`, `+0.000047` vs Simplex v6). |
| **Matrix-Free ALL-PAIRS LR (`lam_p=4000`)** | [`train_matrixfree_allpairs_lr.py`](./code/staircase_pipeline/train_matrixfree_allpairs_lr.py) | **`0.835835`** | `0.835840 ± 0.000648` | `0.541193` | `0.350921` | — | Zero trees, zero selection bias: **all 351 unbiased 2-way pairs** + exact tokens (`~250 MB` RAM); beats `stair_pair_c003` & `c006` solo! |
| **Matrix-Free ALL-PAIRS LR (`lam_p=600`)** | [`train_matrixfree_allpairs_lr.py`](./code/staircase_pipeline/train_matrixfree_allpairs_lr.py) | `0.835052` | `0.835057 ± 0.000680` | `0.539760` | `0.351557` | — | Sharp unbiased cliff diversity (`+0.0949 ± 0.0060` Ridge weight / **`6.5%`** Simplex!). |
| **TabM-D Exact GPU (`tabm_k=16, bs=2048`)** | [`tabm_exact_gpu/`](./code/tabm_exact_gpu/) | `0.834720` | `0.834801 ± 0.001563` | `0.537979` | `0.352059` | — | **`+158 bps`** vs old `tabm_gpu` (`F1=0.835824, F4=0.835739`, `F2=0.831706`); **`7.0%`** Simplex weight (`r=0.9856` vs CB6, `0.9874` vs XGB2). |
| **Nested Ridge Meta-Stack v8 (24 Models)** | [`realmlp_exact_gpu/`](./code/realmlp_exact_gpu/) | `0.837135` | — | — | `0.349664` | **`0.83851`** | Adds calibrated `realmlp_exact_gpu` + `pure_te_lgb4/xgb3` (`C=0.01`, `4/5` folds vs `v6`, **`max_sd=0.0215`**, Ref `60700073`). |
| **Zero-Orig 22m Hedge (`C=0.01`)** | [`realmlp_exact_gpu/`](./code/realmlp_exact_gpu/) | `0.837115` | — | — | `0.349680` | **`0.83851`** | Pure synthetic (**zero `orig` rows**): **`+0.000154`** over old `v4` hedge (`0.836961`), ties `v8` on Public LB (Ref `60700078`). |
| **Nested Ridge Meta-Stack v6 (21 Models)** | [`catboost_exact_gpu/`](./code/catboost_exact_gpu/) | **`0.837123`** | — | — | `0.349676` | **`0.83849`** | Adds GPU `exact_cb4` + `exact_cb6` (`C=0.01`, **`5/5` folds won vs `v5`**, Ref `60661765`, **Rank `1,231 / 3,235`**). |
| **RealMLP-TD Exact GPU (`use_ls=False`)** | [`realmlp_exact_gpu/`](./code/realmlp_exact_gpu/) | **`0.836096`** | `0.836113 ± 0.000605` | `0.542170` | `0.350646` | — | **`+0.003711` AUC / `-0.013458` LL** vs Dec 1 `RealMLP` (`r=0.9939` vs XGB, `0.9931` vs CB, `0.9840` vs TabM). |
| **Nested Simplex Blend v6 (21 Models)** | [`catboost_exact_gpu/`](./code/catboost_exact_gpu/) | **`0.837001`** | — | — | `0.349791` | — | Pure non-negative simplex (`max_sd=0.0159`) crosses `0.8370`! |
| **Zero-Orig 21m Hedge (`C=0.01`)** | [`train_pure_te_gbdt.py`](./code/staircase_pipeline/train_pure_te_gbdt.py) | **`0.837106`** | — | — | `0.349685` | — | Pure synthetic (**zero `orig` rows**): `+0.000145` over old `v4` hedge (`0.836961`) — ready to submit tomorrow. |
| **Pure-Synthetic Inner-10F TE LGBM (`leaves=4`)** | [`train_pure_te_gbdt.py`](./code/staircase_pipeline/train_pure_te_gbdt.py) | **`0.836599`** | `0.836603 ± 0.000619` | `0.543796` | `0.350157` | — | Zero `orig` rows; confirms GBDT saturation (`v7` tied `0.837123`, `LL=0.349673`). |
| **Pure-Synthetic Inner-10F TE XGB (`depth=3`)** | [`train_pure_te_gbdt.py`](./code/staircase_pipeline/train_pure_te_gbdt.py) | **`0.836539`** | `0.836545 ± 0.000541` | `0.543958` | `0.350177` | — | Zero `orig` rows; boosts zero-orig hedge to **`0.837106`**. |
| **Nested Ridge Meta-Stack v5 (19 Models)** | [`train_orig_te_lgb.py`](./code/staircase_pipeline/train_orig_te_lgb.py) | **`0.837103`** | — | — | `0.349692` | **`0.83846`** | Adds `orig_te_xgb2` + `orig_te_lgb3` (`C=0.2`, **`5/5` folds won vs `v4`**, Ref `60660834`, **Rank `1,248 / 3,233`**). |
| **Exact-Token CatBoost GPU (`depth=4`)** | [`catboost_exact_gpu/`](./code/catboost_exact_gpu/) | **`0.836507`** | `0.836512 ± 0.000541` | `0.543537` | `0.350255` | — | Native ordered exact-value categoricals (`+0.000630` vs old `std_cb6`; beats Stack v2 solo!). |
| **Exact-Token CatBoost GPU (`depth=6`)** | [`catboost_exact_gpu/`](./code/catboost_exact_gpu/) | **`0.836490`** | `0.836496 ± 0.000515` | `0.543547` | `0.350270` | — | Native ordered exact-value categoricals (`+0.000613` vs old `std_cb6`; **`+0.147` weight in Stack v6**). |
| **Compact 3-Meta (`v4` + `orig_te_xgb2/lgb3`)** | [`train_orig_te_lgb.py`](./code/staircase_pipeline/train_orig_te_lgb.py) | **`0.837073`** | — | — | `0.349715` | — | Low-DOF 3-parameter blend (`5/5` folds won vs `v4`). |
| **Nested Ridge Meta-Stack v4 (17 Models)** | [`train_pair_staircase_lr.py`](./code/staircase_pipeline/train_pair_staircase_lr.py) | **`0.836961`** | — | — | `0.349807` | **`0.83834`** | Adds 5 convex exact-value/pairwise Staircase LRs to all 12 GBDT/NN/GAM models (`C=0.2`, **`5/5` folds won vs `v3_lr`**, Ref `60659172`, **Rank `1,322 / 3,231`**). |
| **Orig-Aug Inner-10F TE XGBoost (`depth=2`)** | [`train_orig_te_lgb.py`](./code/staircase_pipeline/train_orig_te_lgb.py) | **`0.836660`** | `0.836663 ± 0.000580` | **`0.544097`** | **`0.350093`** | — | **Best single model** (`sm=80/40`, `orig` train-only, **`+0.296` weight in Stack v5**; beats Stack v2 solo!). |
| **Orig-Aug Inner-10F TE LGBM (`leaves=3`)** | [`train_orig_te_lgb.py`](./code/staircase_pipeline/train_orig_te_lgb.py) | **`0.836654`** | `0.836661 ± 0.000617` | `0.543913` | `0.350115` | — | Strongest LGBM single model (`sm=80/40`, `orig` train-only, **`+0.217` weight in Stack v5**; beats Stack v2 solo!). |
| **Compact 6-Meta Ridge (`v2` + 5 Staircase LRs)** | [`train_pair_staircase_lr.py`](./code/staircase_pipeline/train_pair_staircase_lr.py) | **`0.836946`** | — | — | `0.349822` | — | Low-DOF 6-parameter nested Ridge (`C=0.05`, **`5/5` folds won vs `v3_lr`**). |
| **Nested Ridge `v3_lr` (`v2` + 3 Staircase LRs)** | [`train_diffreg_and_eb.py`](./code/staircase_pipeline/train_diffreg_and_eb.py) | **`0.836880`** | — | — | `0.349881` | **`0.83830`** | `v2` + `c01`/`c08`/`diff` (`C=0.05`, `5/5` folds won vs `v2`, Ref `60657192`, **`+0.00064` LB** → **Rank 1,339**). |
| **Closed-Form `v2 + Newton_mi` (`lam=40..80`)** | [`train_diffreg_and_eb.py`](./code/staircase_pipeline/train_diffreg_and_eb.py) | **`0.836808`** | — | — | `0.349944` | — | 1-hyperparameter Empirical-Bayes 1-step Newton residual on exact `monthly_income` (`+0.000309` over `v2`). |
| **Nested Simplex `v3_lr` (`v2` + 3 Staircase LRs)** | [`train_diffreg_and_eb.py`](./code/staircase_pipeline/train_diffreg_and_eb.py) | **`0.836804`** | — | — | `0.349960` | — | Constrained non-negative simplex (`0.668 v2 + 0.128 c01 + 0.098 c08 + 0.107 diff`, `5/5` folds won vs `v2`). |
| **Nested Ridge Meta-Stack v2 (12 Models)** | [`nested_stack.py`](./code/ensemble/nested_stack.py) | **`0.836499`** | — | — | `0.350230` | **`0.83766`** | Adds pulled GPU `std_cb6`/`res_cb4/5` + `tabm_gpu`/`realmlp_gpu` (`C=0.2`, Ref `60654018`). |
| **Nested Simplex Blend v2 (12 Models)** | [`nested_stack.py`](./code/ensemble/nested_stack.py) | **`0.836448`** | — | — | `0.350271` | — | Non-negative simplex (`0.406 res_xgb2 + 0.263 std_cb6 + 0.224 res_xgb3 + 0.090 std_lgb7 + 0.018 base_lgb`). |
| **Nested Ridge Meta-Stack v1 (7 Models)** | [`nested_stack.py`](./code/ensemble/nested_stack.py) | **`0.836427`** | — | — | `0.350305` | **`0.83760`** | Strictly nested 5-fold Ridge LR (`C=1.0`, Ref `59199993`). |
| **Nested Simplex Blend v1 (LogLoss)** | [`nested_stack.py`](./code/ensemble/nested_stack.py) | **`0.836394`** | — | — | `0.350328` | — | Non-negative simplex weights (`0.496 res_xgb2 + 0.271 res_xgb3 + 0.150 std_lgb7 + 0.083 baseline_lgb`). |
| **Equal Logit Blend (Top 4 GBDTs)** | [`nested_stack.py`](./code/ensemble/nested_stack.py) | **`0.836383`** | — | — | `0.350338` | — | Simple average of `res_lgb4 + res_xgb3 + res_xgb2 + std_lgb7`. |
| **Residual XGBoost (`max_depth=2`)** | [`train_residual_gbdt.py`](./code/residual_gbdt/train_residual_gbdt.py) | **`0.836331`** | `0.836334 ± 0.000618` | **`0.543145`** | **`0.350379`** | — | `base_margin` from 3-fold inner nested Spline-GAM (`AvgIter=2878`); best single model so far. |
| **Residual XGBoost (`max_depth=3`)** | [`train_residual_gbdt.py`](./code/residual_gbdt/train_residual_gbdt.py) | **`0.836293`** | `0.836295 ± 0.000602` | `0.542977` | `0.350422` | — | `base_margin` from nested Spline-GAM (`AvgIter=1977`). |
| **Residual LightGBM (`num_leaves=4`)** | [`train_residual_gbdt.py`](./code/residual_gbdt/train_residual_gbdt.py) | **`0.836244`** | `0.836248 ± 0.000603` | `0.542987` | `0.350455` | — | `init_score` from nested Spline-GAM + `cat_smooth=50`, `min_data_per_group=500` (`AvgIter=2662`). |
| **Standalone Regularized LGBM (`leaves=7`)** | [`train_residual_gbdt.py`](./code/residual_gbdt/train_residual_gbdt.py) | **`0.835969`** | `0.835974 ± 0.000536` | `0.542206` | `0.350720` | — | Shallow trees + `cat_smooth=50` prevents `job_role` overfitting (`+44.8 bps` vs baseline). |
| **Standalone CatBoost GPU (`depth=6`)** | [`catboost_gpu/`](./code/catboost_gpu/) | **`0.835877`** | — | `0.542241` | `0.350785` | `0.83690` *(suite)* | Biggest GBDT diversity boost (`r=0.99479` vs `res_xgb2`, weight `~0.182` in Stack v4). |
| **Pairwise Staircase LR (`C=0.003`, convex)** | [`train_pair_staircase_lr.py`](./code/staircase_pipeline/train_pair_staircase_lr.py) | **`0.835789`** | `0.835794 ± 0.000548` | `0.540873` | `0.351058` | — | Zero trees! Exact tokens + 16 domain floor/cat pairs + diff-L2 `mi_scale=1.8`. |
| **Pairwise Staircase LR (`C=0.006`, convex)** | [`train_pair_staircase_lr.py`](./code/staircase_pipeline/train_pair_staircase_lr.py) | **`0.835712`** | `0.835717 ± 0.000549` | `0.541345` | `0.350976` | — | Zero trees! Sharp exact `monthly_income` (`mi_scale=3.0`); **`+0.265` weight in Stack v4**. |
| **Exact-Value Staircase LR (`C=0.01`, convex)** | [`train_staircase_lr.py`](./code/staircase_pipeline/train_staircase_lr.py) | **`0.835570`** | `0.835573 ± 0.000704` | `0.540769` | `0.351148` | — | Pure 1D linear exact tokens + floor/dec1/MI-chunks (`+254.4 bps` over `Spline-GAM`, beats `baseline_lgb`!). |
| **Residual CatBoost GPU (`depth=4`)** | [`catboost_gpu/`](./code/catboost_gpu/) | **`0.835565`** | — | `0.541793` | `0.351032` | — | `baseline` from 3-fold inner nested Spline-GAM (Kaggle GPU). |
| **LightGBM Baseline (Raw 27 Features)** | [`baseline.py`](./code/baseline/baseline.py) | **`0.835521`** | `0.835529 ± 0.000499` | `0.541180` | `0.351128` | **`0.83701`** | `num_leaves=31`, early stopping (`AvgIter=400`), Ref `59193024` (`baseline_lgb_submission.csv`). |
| **Residual CatBoost GPU (`depth=5`)** | [`catboost_gpu/`](./code/catboost_gpu/) | **`0.835478`** | — | `0.541525` | `0.351116` | — | `baseline` from 3-fold inner nested Spline-GAM (Kaggle GPU). |
| **Diff-L2 Staircase LR (`C=0.01, mi_scale=3.0`)** | [`train_diffreg_and_eb.py`](./code/staircase_pipeline/train_diffreg_and_eb.py) | **`0.835270`** | `0.835276 ± 0.000667` | `0.540418` | `0.351368` | — | Pure 1D linear, unshrunk exact `monthly_income` (`eff_C=0.09`). |
| **Exact-Value Staircase LR (`C=0.08`, convex)** | [`train_staircase_lr.py`](./code/staircase_pipeline/train_staircase_lr.py) | **`0.835097`** | `0.835102 ± 0.000717` | `0.540467` | `0.351500` | — | Less L2 shrinkage on rare exact `monthly_income` tokens (`+0.333e-3` convex w/ `v2`). |
| **TabM-D GPU (`tabm_k=32`)** | [`tabm_realmlp_gpu/`](./code/tabm_realmlp_gpu/) | **`0.833142`** | — | `0.536412` | `0.353154` | `0.83430` *(blend)* | Low correlation (`r=0.98636`); weight jumps to **`+0.196–0.202` in Stack v4**! |
| **Sparse 1D Spline-GAM (Nested Stage 1)** | [`train_spline_gam.py`](./code/spline_gam/train_spline_gam.py) | **`0.833026`** | `0.833027 ± 0.000585` | `0.536665` | `0.353162` | — | Cubic B-splines (`n_knots=8`, `newton-cholesky`) + 3-fold inner nested OOF margins. |
| **RealMLP-TD GPU** | [`tabm_realmlp_gpu/`](./code/tabm_realmlp_gpu/) | **`0.832385`** | — | `0.535448` | `0.364104` | — | Miscalibrated logits (`-1.597±1.006` vs `-2.20±1.62`). |
| **Logistic Regression Baseline** | [`baseline.py`](./code/baseline/baseline.py) | **`0.831049`** | `0.831050 ± 0.000402` | `0.531608` | `0.355552` | — | `StandardScaler` + `OneHotEncoder` inside each fold. |

### Key Empirical Ablation Findings (Fold 0)
- **Preventing Feature Dilution & Categorical Overfitting:** Adding 40+ engineered ratios + high-cardinality pair categoricals dropped Fold 0 AUC (`0.835730` → `0.834422`), and even 8 clean ratios hurt (`0.835840` → `0.835703`). By contrast, smoothing `job_role` splits (`cat_smooth=50, min_data_per_group=500`) and reducing `num_leaves` (`31 → 15 → 7`) lifted Fold 0 from `0.835464` → `0.836061`.
- **Spline-GAM Residual Boosting Sweet Spot:** Offloading smooth 1D curves into `Spline-GAM` (`0.833026`) lets shallow interaction trees (`num_leaves=4` / `max_depth=2..3`) focus purely on 2-way/3-way thresholds (`0.836331` single-model OOF AUC).
- **`max_bin` vs. Original Data:** `max_bin=512/1024` (`0.836388`/`0.836424`) gave no lift over `255` (`0.836425`), whereas appending the 5k-row `employee_attrition_hr_2026.csv` lifted `Std LGBM7` Fold 0 (`0.835982` → **`0.836027`**).

### Kaggle GPU Experiment Notebooks (Completed & Pulled Locally)
- [`code/tabm_realmlp_gpu/`](./code/tabm_realmlp_gpu/) (`model.ipynb` + `kernel-metadata.json`): 5-Fold `TabM_D_Classifier` (`0.833142`) + `RealMLP_TD_Classifier` (`0.832385`, miscalibrated `LogLoss=0.364104`). Completed Dec 1; OOF/test `.npy` pulled to `oof_preds/`.
- [`code/catboost_gpu/`](./code/catboost_gpu/) (`model.ipynb` + `kernel-metadata.json`): 5-Fold nested `Spline-GAM` + GPU Residual CatBoost (`res_cb4=0.835565`, `res_cb5=0.835478`) + Standalone CatBoost (`std_cb6=0.835877`). Completed Dec 1; OOF/test `.npy` pulled to `oof_preds/`.
