# Playground Series S6E11 — Private Leaderboard Shakeup Post-Mortem

**Competition:** [Predicting Credit Card Fraud (`playground-series-s6e11`)](https://www.kaggle.com/competitions/playground-series-s6e11)  
**Metric:** ROC-AUC (700,000 train rows, ~1.67% fraud rate; 299,984 test rows split 20% Public / 80% Private)  
**Final Official Rank:** **2,115 / 3,768** (`0.94446` Private LB / `0.95826` Public LB)  
**Best Unselected Private LB Submission:** **`grand_champion_meta_stack_submission.csv` (`0.94924` Private LB)** — only `0.00095` behind #1 (`0.95019`)

---

## 1. Executive Summary

Our model pipeline achieved two very different outcomes depending on whether we look at **true out-of-fold generalization** or **post-processed Public LB chasing**:

- **True Generalization Peak (Nov 17–21):** Our pure, unmasked regularized 52-model meta-stacker (`grand_champion_meta_stack_submission.csv`, Ridge LR $C=0.005$ in logit-rank space) scored **`0.95240` Public LB** and **`0.94924` Private LB** — within **`0.00095`** of the competition winner (`Millky`, `0.95019`) and **`0.00051`** of 10th place (`0.94975`).
- **Selected Endgame Submissions (Nov 30):** Our selected V26 submissions (`sovereign_tri_summit_apex_v26_zall22` at **`0.95826` Public / `0.94446` Private** and `sovereign_cv953766_shield_v26_zall22` at **`0.95422` Public / `0.94419` Private**) dropped by **-0.01380** and **-0.01003** respectively on the 80% Private split, ranking **2,115th** instead of contending near the top.

In short, **we did not lack strong models — we overwrote a `0.94924` generalizing ensemble with target-leaked hard rank-clamping (`ZALL`), high-dimensional pooled-OOF optimization, and public-LB-overfit external anchors.**

---

## 2. Empirical Trajectory: Public LB Up vs. Private LB Down

Comparing our milestone submissions chronologically reveals an almost perfect inverse relationship between Public LB climbs and Private LB resilience:

| Date | Submission | Mechanism | 5-Fold CV | Public LB | Private LB | Public → Private Δ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| Nov 17 | `grand_champion_meta_stack_submission.csv` (`58460058`) | 52-model Ridge ($C=0.005$) logit-rank stack, **no ZALL** | `0.951902` | `0.95240` | **`0.94924`** | `-0.00316` |
| Nov 17 | `gpt2_gbdt_resnet_hybrid_submission.csv` (`58459063`) | 49.5% GPT-2 + 47.2% GBDT + 3.3% ResNet, **no ZALL** | `0.951631` | `0.95218` | **`0.94911`** | `-0.00307` |
| Nov 21 | `sovereign_6pillar_dual_gpt2_guardrail_submission.csv` (`58663067`) | 6-pillar blend + minimal 5-zone manifold | — | `0.95203` | **`0.94904`** | `-0.00299` |
| Nov 22 | `sovereign_cv952643_shield_submission.csv` (`58716614`) | Shield V2 + `ZALL_6` | `0.952643` | `0.95301` | **`0.94842`** | `-0.00459` |
| Nov 24 | `sovereign_cv952652_shield_submission.csv` (`58842148`) | Shield V4 + 10-zone manifold | `0.952652` | `0.95302` | **`0.94839`** | `-0.00463` |
| Nov 28 | `sovereign_power_scaled_quad_apex_v20_zall21_submission.csv` (`59041334`) | Dual-Shield Apex V20 + `ZALL_21` | `0.953216` | `0.95581` | **`0.94610`** | `-0.00971` |
| Nov 29 | `sovereign_cv953424_shield_v24_zall21_submission.csv` (`59117762`) | 49D Shield V24 + `ZALL_21` (11.2% test) | `0.953424` | `0.95452` | **`0.94643`** | `-0.00809` |
| Nov 29 | `sovereign_dual_shield_sota_apex_v24_zall21_submission.csv` (`59117777`) | 95% Areeb99 + 5% V24 + `ZALL_21` | `0.953424` | `0.95806` | **`0.94562`** | `-0.01244` |
| Nov 29 | `sovereign_cv953469_shield_v25_zall21_submission.csv` (`59118515`) | 57D Shield V25 + `ZALL_21` | `0.953469` | `0.95402` | **`0.94515`** | `-0.00887` |
| Nov 29 | `sovereign_dual_shield_sota_apex_v25_zall21_submission.csv` (`59118550`) | 95% Areeb99 + 5% V25 + `ZALL_21` | `0.953469` | `0.95807` | **`0.94559`** | `-0.01248` |
| Nov 30 | `sovereign_dual_shield_sota_apex_v26_zall22_submission.csv` (`59169887`) | 95% Areeb99 + 5% V26 + `ZALL_22` (15.5% test) | `0.953766` | **`0.95826`** | **`0.94454`** | `-0.01372` |
| Nov 30 | `sovereign_tri_summit_apex_v26_zall22_submission.csv` (`59170055`, **Selected**) | 50% Areeb99 + 45% Dennis V82 + 5% V26 + `ZALL_22` | `0.953766` | **`0.95826`** | **`0.94446`** | `-0.01380` |
| Nov 30 | `sovereign_cv953766_shield_v26_zall22_submission.csv` (`59169976`, **Selected**) | 57D Shield V26 + `ZALL_22` (46,584 clamped test rows) | `0.953766` | `0.95422` | **`0.94419`** | `-0.01003` |
| Nov 30 | `sovereign_cv954792_shield_v27_zall23_submission.csv` (`59170724`) | 57D Shield V27 + `ZALL_23` (67,661 clamped test rows) | `0.954792` | `0.94837` | **`0.93559`** | `-0.01278` |

Every expansion of `ZALL` and every step toward Public LB anchors produced a **monotonic drop** in Private LB (`0.94924` → `0.94842` → `0.94643` → `0.94515` → `0.94419` → `0.93559`), even as local CV and Public LB appeared to climb.

---

## 3. Root-Cause Breakdown

### Cause 1: In-Sample Target Leakage in Zero-Fraud Manifold Mining (`ZALL`)
Scripts such as `mine_zall_22_expansion.py`, `evaluate_ahmed_and_zall21.py`, and `screen_3way_manifold.py` mined multi-way rules by checking `frauds == 0` across **all 700,000 training rows simultaneously**, and then forward-selected rules that raised pooled 5-fold OOF ROC-AUC.

Why this broke CV and killed Private LB:
1. **CV Illusion:** Because rules were selected using the full training target `y`, `y[zall_mask].sum() == 0` held across every single CV fold by construction. Clamping those rows to the bottom of the ranking (`[0, coverage]`) yielded **zero false negatives in CV**, artificially inflating CV (`0.952` → `0.953766` → `0.954792`).
2. **Hard Rank Clamping Disasters on Unseen Test Rows:** `ZALL_22` partitioned the entire 299,984-row test set at rank `0.155288`:
   - All **46,584 rows** inside `ZALL_22` (15.53% of test) were forced into `[0.0000017, 0.155287]`.
   - Yet our unmasked `grand_champion_meta_stack` predicted rank **`> 0.50` on 3,414 of those rows** (`> 0.20` on `15,283` rows, `> 0.90` on `119` rows, `> 0.95` on `28` rows, max `0.9926`).
3. **Out-of-Fold Proof:** Re-running simple 2-way `0`-fraud rule discovery (`support >= 600`) strictly on 4 folds of `train.csv` and evaluating on the held-out Fold 0 produced:
   - **4-Fold Train:** `55,535` rows (`9.92%`), **`0` frauds**
   - **Held-Out Fold 0:** `13,994` rows (`10.00%`), **`7` frauds (`0.050%`)**
   - On a 240,000-row Private split (~4,008 frauds at ~1.67% base rate), even a `0.05%–0.10%` false-negative rate inside `ZALL_22`'s ~37,267 private rows introduces ~20–37 frauds clamped to rank `~0.08` instead of `~0.60–0.90`. Under ROC-AUC, dropping ~25 true frauds by ~0.65 rank costs `~25 / 4008 * 0.65 ≈ 0.0041–0.0055` AUC — matching the exact observed gap between `0.94924` and `0.94419` (`-0.00505`).

### Cause 2: Overfitting the 20% Public Split via LB Feedback ("Survivor Bias")
Because the 20% Public split has only ~60,000 rows (~1,000 frauds), individual low-rate cells can happen to contain `0` frauds on the Public split by Poisson luck while containing multiple frauds on the 4× larger Private split (~240,000 rows).
- Rules and manifold expansions that happened to avoid Public split frauds (`ZALL_21`, `ZALL_22`) improved Public LB and were kept.
- Rules that hit Public split frauds (`ZALL_23`, dropping Public LB to `0.94837`) were rejected.
- Using Public LB pass/fail to gate rule sets turned the 20% Public split into a training set for post-processing selection, causing severe divergence against the 80% Private split.

### Cause 3: 59-Parameter Pooled-OOF Nelder-Mead Overfitting (`Shield V26`)
`optimize_57d_shield_v26_engine.py` optimized 57 continuous directional/interaction basis weights plus the sigmoid gate `(r0, k)` using Nelder-Mead directly on **pooled full OOF** (evaluated under the leaked `ZALL_22` mask) without nested out-of-fold validation of the meta-weights.
- By contrast, `grand_champion_meta_stack` used strongly regularized Ridge Logistic Regression (`C=0.005`) on logit-ranks inside strict 5-fold CV (`meta_stacker.py`), preventing extreme positive/negative interaction weights (`sum(|w|) = 3.92` in `shield_v26_params.json`).

### Cause 4: Anchoring 95% on Public-LB-Overfit External Blends (`Areeb99` / `Dennis V82`)
In `Tri-Summit` and `Dual-Shield Apex` V24–V26, 95% of the submission came from top public leaderboard blends (`areebbb_095799` / `dennis_v82`, which themselves had correlation `0.9944` with each other and only `0.963–0.967` with `grand_champion`).
- Even before `ZALL_22`, in V24 (`ZALL_21`), standalone `Shield V24` scored **`0.94643`** Private LB while `Dual-Shield Apex V24` (95% Areeb99 + 5% V24) scored lower at **`0.94562`**.
- The entire `~0.958` public leaderboard cluster appears to have been heavily tuned to the 20% Public split (dropping ~0.008–0.014 across the board on Private LB, where #1 finished at `0.95019`).

---

## 4. Guardrails for Future Competitions (S6E12+)

1. **Zero-Tolerance Rule for Full-Train Target Filtering:** Never mine subgroup filters, hard masks, or threshold rules on `train` using `y` outside nested CV folds. Any post-processing rule must be discovered *inside* the 4 training folds and validated on the held-out fold, and should apply **soft Bayesian shrinkage / prior regularization**, never hard rank-clamping (`rank = 0`) on 10–20% of the dataset.
2. **Monitor Predicted Risk Inside Proposed Masks:** When a post-processing rule clamps rows where strong out-of-fold models predict `rank > 0.90` (`28` rows `> 0.95` inside `ZALL_22`), treat that disagreement as a red flag rather than an "opportunity for free AUC."
3. **Require Nested CV for Any High-Dimensional Meta-Learner:** If optimizing $>5\text{–}10$ meta-weights or non-linear gates, always run nested out-of-fold validation and keep a strongly regularized baseline (e.g., Ridge LR $C \le 0.01$ or non-negative simplex) as a mandatory benchmark.
4. **Never Select Against Public LB When Adversarial Shift / Rare-Event Variance Is High:** Always reserve **at least one of the two final selections** for your purest, un-post-processed, strictly nested-CV model (`grand_champion_meta_stack` equivalent) rather than making both selections share the same post-processing risk (`ZALL_22`).
5. **Measure Both Selections' Pairwise Independence:** Selecting `Tri-Summit V26 (ZALL_22)` and `Shield V26 (ZALL_22)` meant *both* final tickets shared the exact same `ZALL_22` failure mode (and `rho` correlation was high). True hedging requires one selection completely free of heuristic masks and public kernel blends.
