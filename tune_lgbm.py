"""Findings-as-features + LightGBM tuning screen. Run: python tune_lgbm.py (from this folder)."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from ensemble import build
from branch_models import SEED


def findings(X):
    F = pd.DataFrame(index=X.index)
    F["credit_over_goods_1_2"] = (X.credit_goods > 1.2).astype(int)
    F["young_short_tenure"] = ((X.age < 35) & (X.tenure < 3)).astype(int)
    F["rent_or_parents"] = X.NAME_HOUSING_TYPE.isin(["Rented apartment", "With parents"]).astype(int)
    F["phone_changed_2y"] = (X.DAYS_LAST_PHONE_CHANGE > -730).astype(int)
    F["low_ext_young"] = (X.ext_mean_imp < 0.38).astype(int) * (X.age < 40)
    F["ext_x_tenure"] = X.ext_mean_imp * X.tenure.fillna(0)
    F["ext_imp_x_age"] = X.ext_mean_imp * X.age
    return F


def run(X, y, n, cv, **kw):
    p = dict(n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8,
             subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)
    p.update(kw)
    pr = cross_val_predict(LGBMClassifier(**p), X[:n], y, cv=cv, method="predict_proba")[:, 1]
    return roc_auc_score(y, pr)


def main():
    X, y, n = build()
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    XF = pd.concat([X, findings(X)], axis=1)
    TUNED = dict(n_estimators=1500, learning_rate=0.015, num_leaves=24, min_child_samples=200,
                 colsample_bytree=0.5, reg_lambda=5.0)
    print(f"A default                {run(X, y, n, cv):.4f}", flush=True)
    print(f"B + findings             {run(XF, y, n, cv):.4f}", flush=True)
    print(f"C tuned                  {run(X, y, n, cv, **TUNED):.4f}", flush=True)
    print(f"D tuned + findings       {run(XF, y, n, cv, **TUNED):.4f}", flush=True)


if __name__ == "__main__":
    main()
