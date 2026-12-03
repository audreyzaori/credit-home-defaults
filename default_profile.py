"""Who defaults? Run: python default_profile.py (from this folder)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from branch_models import SEED, load

df, n = load()
t = df[:n].copy()
t["ext_mean_imp"] = t.ext_mean
base = t.TARGET.mean()
print(f"base default rate {base:.3f}\n")


def rate(col, bins=None, q=None):
    s = pd.qcut(t[col], q, duplicates="drop") if q else (pd.cut(t[col], bins) if bins else t[col])
    g = t.groupby(s, observed=True, dropna=False).TARGET.agg(["size", "mean"])
    g["lift"] = g["mean"] / base
    print(f"-- {col}\n{g.round(3).to_string()}\n")


for c in ["ext_mean", "EXT_SOURCE_3", "EXT_SOURCE_2", "EXT_SOURCE_1"]:
    rate(c, q=5)
rate("age", bins=[0, 25, 30, 40, 50, 60, 100])
rate("tenure", bins=[-1, 1, 3, 5, 10, 50])
rate("credit_income", q=5)
rate("annuity_income", q=5)
rate("credit_goods", q=5)
for c in ["CODE_GENDER", "NAME_CONTRACT_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE",
          "income_pattern", "REGION_RATING_CLIENT", "ext_missing", "has_car"]:
    rate(c)
rate("CNT_CHILDREN", bins=[-1, 0, 1, 2, 20])
rate("DAYS_LAST_PHONE_CHANGE", q=5)

print("-- means, defaulters vs not")
num = ["age", "tenure", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "credit_income", "annuity_income",
       "ext_mean", "DAYS_LAST_PHONE_CHANGE"]
print(t.groupby("TARGET")[num].median().T.round(2).to_string())

print("\n-- permutation importance (holdout AUC drop, all features)")
X = df.drop(columns=["SK_ID_CURR", "TARGET"])[:n]
Xa, Xb, ya, yb = train_test_split(X, t.TARGET.astype(int), test_size=0.25, random_state=SEED, stratify=t.TARGET)
m = HGB(learning_rate=0.05, max_iter=300, random_state=SEED, categorical_features="from_dtype").fit(Xa, ya)
pi = permutation_importance(m, Xb, yb, scoring="roc_auc", n_repeats=3, random_state=SEED)
print(pd.Series(pi.importances_mean, X.columns).sort_values(ascending=False).head(12).round(4).to_string())
