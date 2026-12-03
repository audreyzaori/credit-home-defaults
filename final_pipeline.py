"""Final: tuned LightGBM + tuned CatBoost + logistic, 3-seed averaged, logistic stack.
Run: python final_pipeline.py (from this folder). CPU only: GPU CatBoost is not reproducible.
Writes output/submission_final.csv and output/final_preds.npz. Stack is used only if it beats
the best single member by >= 0.001 AUC."""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from branch_models import SEED
from ensemble import build, numeric_view

SEEDS = [0, 1, 2]
LGBM = dict(n_estimators=1500, learning_rate=0.015, num_leaves=24, min_child_samples=200, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0, verbose=-1)
CAT = dict(iterations=1500, learning_rate=0.03, depth=6, verbose=0)


def main():
    X, y, n = build()
    cats = list(X.select_dtypes("category").columns)
    Xc = X.copy()
    for c in cats:
        Xc[c] = Xc[c].astype(object).where(Xc[c].notna(), "missing").astype(str)
    N = numeric_view(X)
    mk = {
        "lgbm": (lambda s: LGBMClassifier(random_state=s, **LGBM), X, SEEDS),
        "catboost": (lambda s: CatBoostClassifier(random_seed=s, cat_features=cats, **CAT), Xc, SEEDS),
        "logreg": (lambda s: LogisticRegression(max_iter=300, C=0.05), N, [0]),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    O, T = {}, {}
    for name, (make, M, seeds) in mk.items():
        oof, pte = np.zeros(n), np.zeros(len(M) - n)
        for s in seeds:
            for a, b in cv.split(M[:n], y):
                m = make(s).fit(M.iloc[a], y.iloc[a])
                oof[b] += m.predict_proba(M.iloc[b])[:, 1] / len(seeds)
                pte += m.predict_proba(M.iloc[n:])[:, 1] / (5 * len(seeds))
        O[name], T[name] = oof, pte
        print(f"{name:9s} AUC={roc_auc_score(y, oof):.4f}", flush=True)

    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    Xm, Xt = pd.DataFrame({k: lg(v) for k, v in O.items()}), pd.DataFrame({k: lg(v) for k, v in T.items()})
    mp = np.zeros(n)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED + 1).split(Xm, y):
        mp[b] = LogisticRegression(max_iter=1000).fit(Xm.iloc[a], y.iloc[a]).predict_proba(Xm.iloc[b])[:, 1]
    stack_auc = roc_auc_score(y, mp)
    best = max(O, key=lambda k: roc_auc_score(y, O[k]))
    best_auc = roc_auc_score(y, O[best])
    print(f"stack     AUC={stack_auc:.4f}  (best single: {best} {best_auc:.4f})")
    meta = LogisticRegression(max_iter=1000).fit(Xm, y)
    print("stack weights:", dict(zip(Xm.columns, meta.coef_[0].round(3))))
    use_stack = stack_auc >= best_auc + 0.001
    final = meta.predict_proba(Xt)[:, 1] if use_stack else T[best]
    print("using:", "stack" if use_stack else f"best single ({best})")

    sub = pd.read_csv("input/sample_submission.csv")
    assert len(sub) == len(final) and np.isfinite(final).all() and final.min() >= 0 and final.max() <= 1
    sub["TARGET"] = final
    sub.to_csv("output/submission_final.csv", index=False)
    np.savez("output/final_preds.npz", **{f"oof_{k}": v for k, v in O.items()},
             **{f"test_{k}": v for k, v in T.items()})


if __name__ == "__main__":
    main()
