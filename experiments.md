# Experiment log: Credit Home Defaults

Metric: AUC (leaderboard 0.76552 for the first submission, vs CV 0.7630). Lower log loss is better.
Rows marked "chat" were recorded from earlier session output and not re-run; fold scheme was 5-fold, seed 0.
Rows marked "paired" use `cv_harness.py` (3 repeats x 5 folds); compare only within the same block.

## Models and stacks (5-fold CV AUC, features as noted)
| Experiment | AUC | Source |
|---|---|---|
| Branch models stacked (6 buckets) | 0.7535 | chat |
| Single HGB, all 32 raw + engineered features | 0.7520 | chat |
| + EXT_SOURCE model imputation, HGB | 0.7546 | chat |
| LightGBM default / CatBoost default / logistic | 0.7588 / 0.7599 / 0.7476 | chat |
| 4-model stack (HGB, LGBM, CatBoost, logistic) | 0.7613 | chat |
| LightGBM tuned (lr .015, 1500, 24 leaves, colsample .5, lambda 5) | 0.7610 | chat |
| CatBoost tuned (depth 6, lr .03, 1500) | 0.7615 | chat |
| **Final: tuned LGBM + CatBoost + logistic, 3 seeds, stack** | **0.7630** | `final_pipeline.py`; leaderboard 0.76552 |

## Ideas that did not help (HGB/LGBM, 5-fold)
- Education x work placement features: work-branch AUC 0.6267 -> 0.6261.
- 16 cross-bucket interaction features: best +0.0005 (noise).
- Findings flags (credit>goods, young+short tenure, rent/parents, phone change): -0.0008 (LightGBM default).

## Monotonic constraints (fast LightGBM, paired 3x5)
| Variant | AUC | PR-AUC | Log loss | AUC gain vs baseline |
|---|---|---|---|---|
| Baseline | 0.7584 | 0.2416 | 0.2461 | n/a |
| A: ext levels + age/tenure + day counts | 0.7581 | 0.2391 | 0.2464 | -0.0003 +/- 0.0002 |
| C: ext levels only | 0.7593 | 0.2410 | 0.2460 | +0.0009 +/- 0.0002 (11/15 folds) |
Note: SE is optimistic (overlapping folds). An earlier run with an over-broad constraint set (all `ext_*` columns)
and a log-loss labelling bug was invalid and is not recorded here. `annuity_credit` is not monotone (6.4, 6.0, 9.9, 10.0, 8.0%).

## Models unlike the trees (5-fold OOF, same folds; `diverse_members.py`, `diverse_stack.py`)
| Member | AUC | Corr with CatBoost (logit) |
|---|---|---|
| EBM (10 interactions) | 0.7600 | 0.960 |
| ExtraTrees | 0.7449 | 0.926 |
| MLP (128,64) | 0.7357 | 0.878 |
Stack gains over the current LGBM+CatBoost+logreg stack (0.7630): +ebm +0.0004, +extratrees +0.0001, +mlp 0.0000,
all three +0.0004. Meta-splits only vary the stacker, not the base predictions, so these gains carry more uncertainty
than their tight range suggests. Conclusion: diversity is not a lever here. EBM alone is only 0.003 below the stack.

## Pruning (LightGBM on CatBoost-ranked features, one 75/25 holdout)
Top 20 of 66 features: 0.7535 vs 0.7545 all; top 12: 0.7521; top 8: 0.7465.
