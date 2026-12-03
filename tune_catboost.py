"""CatBoost config screen. Run: python tune_catboost.py (from this folder). Fixed seed/folds."""
import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from branch_models import SEED
from ensemble import build

CONFIGS = {
    "default d6 lr.06 600": dict(iterations=600, learning_rate=0.06, depth=6),
    "d6 lr.03 1500": dict(iterations=1500, learning_rate=0.03, depth=6),
    "d5 lr.03 1500 l2=10": dict(iterations=1500, learning_rate=0.03, depth=5, l2_leaf_reg=10),
    "d7 lr.03 1500 l2=10": dict(iterations=1500, learning_rate=0.03, depth=7, l2_leaf_reg=10),
    "d6 lr.03 1500 l2=10 rs=2": dict(iterations=1500, learning_rate=0.03, depth=6, l2_leaf_reg=10,
                                      random_strength=2),
}

if __name__ == "__main__":
    X, y, n = build()
    cats = list(X.select_dtypes("category").columns)
    for c in cats:
        X[c] = X[c].astype(object).where(X[c].notna(), "missing").astype(str)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for name, kw in CONFIGS.items():
        p = np.zeros(n)
        for a, b in cv.split(X[:n], y):
            m = CatBoostClassifier(random_seed=SEED, verbose=0, cat_features=cats, **kw)
            m.fit(X.iloc[a], y.iloc[a])
            p[b] = m.predict_proba(X.iloc[b])[:, 1]
        print(f"{name:28s} {roc_auc_score(y, p):.4f}", flush=True)
