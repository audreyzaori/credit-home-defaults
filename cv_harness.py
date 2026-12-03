"""Repeated stratified CV with paired comparison. Import: from cv_harness import cv_scores, compare.
Each repeat uses a different fold split, same splits for every config, so per-fold scores are paired.
Folds from different repeats overlap, so the SE below is optimistic: treat |diff| < 2*SE as noise."""
import numpy as np
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold


def cv_scores(make, X, y, repeats=3, folds=5, seed=0):
    """make() -> fresh model with fit/predict_proba. Returns dict of arrays, one value per fold."""
    out = {"auc": [], "pr_auc": [], "logloss": []}
    for r in range(repeats):
        for a, b in StratifiedKFold(folds, shuffle=True, random_state=seed + r).split(X, y):
            p = make().fit(X.iloc[a], y.iloc[a]).predict_proba(X.iloc[b])[:, 1]
            out["auc"].append(roc_auc_score(y.iloc[b], p))
            out["pr_auc"].append(average_precision_score(y.iloc[b], p))
            out["logloss"].append(log_loss(y.iloc[b], p))
    return {k: np.array(v) for k, v in out.items()}


def summary(name, s):
    return f"{name:28s} AUC {s['auc'].mean():.4f}  PR-AUC {s['pr_auc'].mean():.4f}  logloss {s['logloss'].mean():.4f}"


def compare(base, new, key="auc"):
    d = new[key] - base[key]
    if key == "logloss":
        d = -d  # lower is better: flip so a positive diff always means "new is better"
    se = d.std(ddof=1) / np.sqrt(len(d))
    return f"{key} gain {d.mean():+.4f} +/- {se:.4f} (SE), better in {(d > 0).sum()}/{len(d)} folds"
