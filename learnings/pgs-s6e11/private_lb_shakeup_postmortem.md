# PGS-S6E11 — Private LB Shakeup Post-Mortem

- **Outcome:** Rank **2,115 / 3,768** (`0.95826` Public → `0.94446` Private, vs. #1 `0.95019`).
- **Best Unselected Submission:** `grand_champion_meta_stack_submission.csv` (`58460058`) hit **`0.94924` Private LB** (`0.95240` Public, only `0.00095` behind #1).

## Why We Shook Down
1. **In-Sample Target Leakage (`ZALL`):** Zero-fraud rules mined against all 700k train labels guaranteed 0 false negatives in CV, then hard-clamped **46,584 test rows (15.53%)** in `ZALL_22` into `[0, 0.1553]`—including **3,414 rows** where `grand_champion` predicted `>0.50` (`119` `>0.90`). Re-running 2-way rules strictly out-of-fold left **7 frauds (0.050%)** in Fold 0, explaining the monotonic Private LB collapse:
   - Unmasked 52-model stack (`0.94924`) → `ZALL_6` (`0.94842`) → `ZALL_21` (`0.94643` / `0.94515`) → `ZALL_22` (`0.94419`) → `ZALL_23` (`0.93559`).
2. **20% Public LB Survivor Bias:** Keeping rules that passed the 60k Public split (`ZALL_21/22`) and dropping ones that failed (`ZALL_23`) overfit Public LB while exposing the 4× larger Private split.
3. **Pooled-OOF Overfitting:** `Shield V26` tuned 59 Nelder-Mead parameters on pooled OOF under `ZALL_22`, whereas regularized Ridge LR (`C=0.005`) generalized far better.
4. **Public-Kernel Anchoring:** 95% reliance on Public-tuned `Areeb99` / `Dennis V82` underperformed our own standalone `Shield V24` on Private LB (`0.94562` vs. `0.94643`).

## Rules for Future Competitions
- **No full-train target masks or hard rank clamping.** All rules/encoders fit strictly inside CV folds.
- **No LB-driven rule selection.** Trust nested CV (`ROC-AUC` + `LogLoss`).
- **Reserve 1 of 2 final selections** for our purest, un-post-processed nested-CV ensemble.
