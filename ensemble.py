"""Multi-model vote on the improved feature set. Run: python ensemble.py (from this folder).
Members: HGB, LightGBM, CatBoost, logistic. Combines by rank-average (vote) and logistic stack."""
import os
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from branch_models import SEED, load
from ext_features import add_ext


def build():
    df, n = load()
    X = pd.concat([df.drop(columns=["SK_ID_CURR", "TARGET"])] + list(add_ext(df).values()), axis=1)
    return X, df.TARGET[:n].astype(int), n


def numeric_view(X):
    cats = X.select_dtypes("category").columns
    N = pd.get_dummies(X, columns=list(cats), dtype=float)
    N = N.fillna(N.median())
    return ((N - N.mean()) / N.std().replace(0, 1)).clip(-5, 5)


def members(X):
    cats = list(X.select_dtypes("category").columns)
    Xc = X.copy()
    for c in cats:
        Xc[c] = Xc[c].astype(object).where(Xc[c].notna(), "missing").astype(str)  # CatBoost rejects NaN cats
    N = numeric_view(X)
    return {
        "hgb": (lambda: HGB(learning_rate=0.05, max_iter=300, random_state=SEED, categorical_features="from_dtype"), X),
        "lgbm": (lambda: LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=100,
                                        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED,
                                        verbose=-1), X),
        "catboost": (lambda: CatBoostClassifier(iterations=600, learning_rate=0.06, depth=6, random_seed=SEED,
                                                verbose=0, cat_features=cats), Xc),
        "logreg": (lambda: LogisticRegression(max_iter=300, C=0.05), N),
    }


def main():
    X, y, n = build()
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    O, T = {}, {}
    for name, (mk, M) in members(X).items():
        oof, pte = np.zeros(n), np.zeros(len(M) - n)
        for a, b in cv.split(M[:n], y):
            m = mk().fit(M.iloc[a], y.iloc[a])
            oof[b] = m.predict_proba(M.iloc[b])[:, 1]
            pte += m.predict_proba(M.iloc[n:])[:, 1] / 5
        O[name], T[name] = oof, pte
        print(f"{name:9s} AUC={roc_auc_score(y, oof):.4f}", flush=True)

    rk = lambda d, k: np.mean([rankdata(v) / len(v) for v in d.values()], axis=0)
    print(f"{'rank vote':9s} AUC={roc_auc_score(y, rk(O, 0)):.4f}")

    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    Xm, Xt = pd.DataFrame({k: lg(v) for k, v in O.items()}), pd.DataFrame({k: lg(v) for k, v in T.items()})
    mp = np.zeros(n)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED + 1).split(Xm, y):
        mp[b] = LogisticRegression(max_iter=1000).fit(Xm.iloc[a], y.iloc[a]).predict_proba(Xm.iloc[b])[:, 1]
    print(f"{'stack':9s} AUC={roc_auc_score(y, mp):.4f}")
    meta = LogisticRegression(max_iter=1000).fit(Xm, y)
    print("stack weights:", dict(zip(Xm.columns, meta.coef_[0].round(2))))
    print("corr of OOF preds:\n", Xm.corr().round(3).to_string())

    os.makedirs("output", exist_ok=True)
    sub = pd.read_csv("input/sample_submission.csv")
    sub["TARGET"] = meta.predict_proba(Xt)[:, 1]
    sub.to_csv("output/submission_ensemble.csv", index=False)


if __name__ == "__main__":
    main()
