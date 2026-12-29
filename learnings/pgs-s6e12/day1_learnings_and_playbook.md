# PGS-S6E12 — Learnings Log

- **Setup:** `699,689` train / `299,867` test (`17.79%` positive, `0` nulls), Adversarial AUC = **`0.50050`** (i.i.d.), fixed `StratifiedKFold(5, shuffle=True, random_state=42)`.
- **Current Best:** Nested Ridge Stack v8 (24 models) = **`0.837135` OOF AUC** (`0.349664` LogLoss, `4/5` folds vs `v6`, `max_sd=0.0215` — queued for Dec 30 submit) | Verified LB best so far: Stack v6 = **`0.837123` CV** / **`0.83849` Public LB** (Ref `60661765`, **Rank `1,231 / 3,235`**).
9. **Calibrated `RealMLP-TD` Exact GPU (`use_ls=False`):** Fixing label-smoothing miscalibration + adding exact tokens, 6 score categorical embeddings, and inner-10F TE jumped **`RealMLP-TD` by `+0.003711` AUC (`0.832385 → 0.836096`) and `-0.013458` LL (`0.364104 → 0.350646`)** in 16 min (`logit -2.210±1.634`, `r=0.9939` vs XGB, `0.9931` vs CB, `0.9840` vs TabM). Lifted **Stack v8** to **`0.837135` (`LL=0.349664`, `max_sd=0.0215`)** and **Zero-Orig 22m Hedge** to **`0.837115` (`LL=0.349680`)**!
7. **Exact-Token CatBoost GPU (`exact_cb4` / `exact_cb6`):** Native ordered target stats on exact `monthly_income` + 13 discrete numerics + dec1/MI chunks jumped CatBoost **`+0.000630`** (`std_cb6` `0.835877` → **`exact_cb4` `0.836507`**, **`exact_cb6` `0.836490`**) and pushed Stack v6 to **`0.837123` CV / `0.83849` LB** (`Simplex LL` also crossed `0.837001`).
8. **GBDT Saturation Confirmed (`pure_te_lgb4/xgb3`):** Adding 2 more pure-synthetic TE trees (`0.836599` / `0.836539`) tied Stack v6 (`0.837123`, `LL: 0.349676 → 0.349673`, `3/5` folds), proving more same-family trees are tapped out. **Huge hedge win:** `Zero-Orig 21m Hedge` jumped **`0.836961 → 0.837106` (`+0.000145`, `LL=0.349685`)**! Remaining leverage is **true model-family diversity** (`realmlp_exact_gpu`, currently queued on Kaggle T4 GPU, since raw `tabm_gpu` still commands `+0.172` weight!).

## Key Findings So Far
1. **Smooth Core + Order-2/3 Interactions:** `LR` (`0.831049`) → `1D Spline-GAM` (`0.833026`) → shallow residual GBDTs on GAM log-odds (`res_xgb2` `0.836331`, `res_xgb3` `0.836293`, `res_lgb4` `0.836244`).
2. **Feature Dilution Confirmed:** Adding 40+ ratios/pair categoricals dropped Fold 0 (`0.835730 → 0.834422`). Smoothing `job_role` (`cat_smooth=50, min_data_per_group=500`) + shallow leaves lifted raw LGBM Fold 0 (`0.835464 → 0.836061`).
3. **Dec 29 GPU Pull (`std_cb6` + `tabm_gpu`):** Lifted CV **`0.836427 → 0.836499`** / LB **`0.83760 → 0.83766`**. `tabm_gpu` weight jumps to **`~0.20`** once Staircase LRs enter the stack!
4. **Dec 29 Major Breakthrough — Exact Discrete Tokens & Integer Cliffs:** `98.1%–100%` of test values appear verbatim in `orig`; `engagement_score` drops `5.6pp` from `5.9 → 6.0`; exact `monthly_income` (5,446 unique integers) carries **`+0.02069` OOF residual correlation** missed by `max_bin=255` trees!
   - Pure convex 1D **Staircase LR** (`c01`: **`0.835570`**, `c08`: `0.835097`, `diff`: `0.835270`) beat `Spline-GAM` by **`+254 bps`** and pushed `v3_lr` to **`0.836880` CV / `0.83830` LB (`+0.00064` LB, `5/5` folds!)**.
   - Closed-form **1-step Empirical-Bayes Newton residual** (`v2 logit + Newton_mi`, `lam=40..80`, 1 hyperparameter!) alone jumped `v2` **`0.836499 → 0.836808`** (`LL=0.349944`).
   - Pure convex **Pairwise Staircase LR** (+16 domain 2-way floor/cat pairs, diff-L2 `mi_scale`): **`stair_pair_c003` = `0.835789`**, **`stair_pair_c006` = `0.835712`** — pushing **17-model Stack v4** to **`0.836961` CV / `LL=0.349807`** (`5/5` folds won vs `v3_lr`).
5. **Margin-Gap Trap Caught:** Using 3-fold inner `staircase_lr_c01` (with exact `monthly_income`) as residual GBDT `init_score` caused a `60 bps` inner-vs-outer gap (`0.835055` vs `0.835657`), capping `stair_res_lgb3` (`0.835974`) and `stair_res_xgb2` (`0.836149`).

6. **Orig-Augmented Inner-10F TE Ultra-Shallow GBDTs:** Vectorized inner-10-fold heavily smoothed TE (`sm=80` on `monthly_income`, `sm=40` on 11 discrete numerics) + inductive per-fold `mi_log_freq` + `5k orig` rows (train-only, `is_orig=1`) produced our two best single models ever — **`orig_te_xgb2` (`0.836660`, `LL=0.350093`)** and **`orig_te_lgb3` (`0.836654`, `LL=0.350115`)** — both beating Stack v2 solo and pushing **19-model Stack v5** to **`0.837103` CV (`LL=0.349692`, `5/5` folds won vs `v4`)**!

## Next Queue
- Verify Stack v5 (`60660834`, `0.837103` CV) Public LB score.
- Pull & stack `pgs-s6e12-catboost-exact-gpu` once its T4 GPU run finishes (~51/60 min elapsed).
- Update docs and choose 2 final leak-free submissions before Dec 31, 2026 23:59 UTC (reserve 1 for highest CV Ridge stack, 1 for lowest-DOF compact/strong-Ridge ensemble).
