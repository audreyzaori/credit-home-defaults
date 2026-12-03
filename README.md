# Credit Home Defaults

My entry for the Home Credit Default Risk tutorial competition. The task is to predict the probability that a loan applicant defaults (TARGET, about 8 percent positives) from 32 tabular columns.

## Result

- Stacked model of tuned LightGBM, CatBoost and logistic regression, with 66 features.
- 5-fold cross-validated AUC: 0.7630.
- Public leaderboard AUC for the first submission: 0.76552. The close match suggests the local validation is reliable.

## Method

- `ext_features.py`: better EXT_SOURCE features, and imputation models that use only non-target columns, so fitting on train and test together does not leak the target.
- `income_buckets.py`: income-pattern buckets built from employment columns. The rules were fixed in advance from domain logic, not tuned on default rates.
- `branch_models.py`: one model per feature bucket, out-of-fold predictions, and a logistic meta-model on top.
- `ensemble.py`: a multi-model vote (HistGradientBoosting, LightGBM, CatBoost, logistic), combined by rank average and a logistic stack.
- `tune_lgbm.py`, `tune_catboost.py`: hyperparameter search.
- `final_pipeline.py`: tuned LightGBM and CatBoost plus logistic regression, averaged over three seeds and stacked. The stack is used only when it beats the best single model by at least 0.001 AUC. It runs on CPU, because GPU CatBoost is not reproducible.
- `cv_harness.py`: repeated 5-fold evaluation (3 repeats), used to compare experiments on the same folds.
- `default_profile.py`: an exploratory look at which features drive default, using permutation importance.
- `experiments.md`: the experiment log, with the AUC of each run.

## Running it

The competition data is not included. Place the competition CSV files in an `input/` folder, then run `python final_pipeline.py` from this folder. It writes `output/submission_final.csv`. Dependencies: pandas, numpy, scikit-learn, lightgbm, catboost.

## Data note

The data belongs to the competition and is not redistributed here.
