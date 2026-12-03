"""One model per feature bucket -> out-of-fold preds -> logistic meta-model.
Run: python branch_models.py   (from this folder)"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from income_buckets import bucket

SEED = 0


def load():
    tr, te = pd.read_csv("input/train.csv"), pd.read_csv("input/test.csv")
    df = pd.concat([tr, te], ignore_index=True)
    df["DAYS_EMPLOYED"] = df.DAYS_EMPLOYED.replace(365243, np.nan)  # sentinel = not employed
    df["CODE_GENDER"] = df.CODE_GENDER.replace("XNA", np.nan)
    d = df
    d["age"] = -d.DAYS_BIRTH / 365
    d["tenure"] = -d.DAYS_EMPLOYED / 365
    d["tenure_frac"] = d.DAYS_EMPLOYED / d.DAYS_BIRTH
    d["income_pattern"] = [bucket(r, False, False) for r in d.itertuples()]
    # education x work "placement"; ranks fixed a priori from domain logic
    d["edu_rank"] = d.NAME_EDUCATION_TYPE.map({"Lower secondary": 0, "Secondary / secondary special": 1,
                                               "Incomplete higher": 2, "Higher education": 3, "Academic degree": 4})
    d["occ_skill"] = d.OCCUPATION_TYPE.map({
        **dict.fromkeys(["Managers", "High skill tech staff", "IT staff", "Accountants", "Medicine staff"], 3),
        **dict.fromkeys(["Core staff", "HR staff", "Secretaries", "Realty agents", "Sales staff", "Drivers",
                         "Security staff", "Private service staff"], 2),
        **dict.fromkeys(["Laborers", "Low-skill Laborers", "Cooking staff", "Cleaning staff",
                         "Waiters/barmen staff"], 1)})  # "Other" stays NaN
    d["placement_gap"] = d.occ_skill - d.edu_rank.clip(upper=3)  # <0 over-educated, >0 over-placed
    peer = d.groupby(["NAME_EDUCATION_TYPE", "OCCUPATION_TYPE"], dropna=False).AMT_INCOME_TOTAL.transform("median")
    d["income_vs_peers"] = np.log(d.AMT_INCOME_TOTAL / peer)
    d["edu_pattern"] = d.NAME_EDUCATION_TYPE.astype(str) + "|" + d.income_pattern
    d["credit_income"] = d.AMT_CREDIT / d.AMT_INCOME_TOTAL
    d["annuity_income"] = d.AMT_ANNUITY / d.AMT_INCOME_TOTAL
    d["credit_goods"] = d.AMT_CREDIT / d.AMT_GOODS_PRICE
    d["annuity_credit"] = d.AMT_ANNUITY / d.AMT_CREDIT  # inverse loan term
    d["income_per_member"] = d.AMT_INCOME_TOTAL / d.CNT_FAM_MEMBERS
    d["has_car"] = d.OWN_CAR_AGE.notna().astype(int)
    ext = d[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    d["ext_mean"], d["ext_min"], d["ext_max"] = ext.mean(1), ext.min(1), ext.max(1)
    d["ext_prod"] = ext.prod(1, skipna=False)
    d["ext_missing"] = ext.isna().sum(1)
    d["bureau_total"] = d.filter(like="AMT_REQ_CREDIT_BUREAU").sum(1, min_count=1)
    for c in df.select_dtypes(["object", "string"]).columns:
        df[c] = df[c].astype("category")
    return df, len(tr)


WORK_V1 = ["NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "OCCUPATION_TYPE", "ORGANIZATION_TYPE",
           "DAYS_EMPLOYED", "tenure", "tenure_frac", "income_pattern"]
BRANCHES = {
    "work_history": WORK_V1 + ["edu_rank", "occ_skill", "placement_gap", "income_vs_peers", "edu_pattern"],
    "money_ratios": ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE", "NAME_CONTRACT_TYPE",
                     "credit_income", "annuity_income", "credit_goods", "annuity_credit", "income_per_member"],
    "credit_reputation": ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "ext_mean", "ext_min", "ext_max",
                          "ext_prod", "ext_missing", "AMT_REQ_CREDIT_BUREAU_HOUR", "AMT_REQ_CREDIT_BUREAU_MON",
                          "AMT_REQ_CREDIT_BUREAU_QRT", "AMT_REQ_CREDIT_BUREAU_YEAR", "bureau_total"],
    "who": ["CODE_GENDER", "age", "NAME_FAMILY_STATUS", "CNT_CHILDREN", "CNT_FAM_MEMBERS"],
    "assets_region": ["NAME_HOUSING_TYPE", "OWN_CAR_AGE", "has_car", "REGION_POPULATION_RELATIVE",
                      "REGION_RATING_CLIENT"],
    "stability": ["DAYS_REGISTRATION", "DAYS_ID_PUBLISH", "DAYS_LAST_PHONE_CHANGE", "FLAG_MOBIL",
                  "FLAG_EMP_PHONE", "FLAG_WORK_PHONE"],
}


def oof_model(X, y, Xte, cv):
    oof, pte = np.zeros(len(X)), np.zeros(len(Xte))
    for a, b in cv.split(X, y):
        m = HGB(learning_rate=0.05, max_iter=300, early_stopping=True, random_state=SEED,
                categorical_features="from_dtype").fit(X.iloc[a], y.iloc[a])
        oof[b] = m.predict_proba(X.iloc[b])[:, 1]
        pte += m.predict_proba(Xte)[:, 1] / cv.get_n_splits()
    return oof, pte


def main():
    df, n = load()
    y = df.TARGET[:n].astype(int)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    O, T = {}, {}
    v1, _ = oof_model(df[WORK_V1][:n], y, df[WORK_V1][n:], cv)  # comparison only, not stacked
    print(f"{'work_history v1':18s} AUC={roc_auc_score(y, v1):.4f}  (before education x work features)")
    for name, cols in BRANCHES.items():
        O[name], T[name] = oof_model(df[cols][:n], y, df[cols][n:], cv)
        print(f"{name:18s} AUC={roc_auc_score(y, O[name]):.4f}")
    allc = [c for c in df.columns if c not in ("SK_ID_CURR", "TARGET")]
    base, bt = oof_model(df[allc][:n], y, df[allc][n:], cv)
    print(f"{'ALL in one model':18s} AUC={roc_auc_score(y, base):.4f}")

    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    Xm = pd.DataFrame({k: lg(v) for k, v in O.items()})
    Xt = pd.DataFrame({k: lg(v) for k, v in T.items()})
    # shuffled folds differ from the base-model folds on purpose: meta CV must not reuse them
    meta_cv = StratifiedKFold(5, shuffle=True, random_state=SEED + 1)
    mp = np.zeros(n)
    for a, b in meta_cv.split(Xm, y):
        mp[b] = LogisticRegression(max_iter=1000).fit(Xm.iloc[a], y.iloc[a]).predict_proba(Xm.iloc[b])[:, 1]
    print(f"{'META (stack)':18s} AUC={roc_auc_score(y, mp):.4f}")
    meta = LogisticRegression(max_iter=1000).fit(Xm, y)
    print("meta weights:", dict(zip(Xm.columns, meta.coef_[0].round(2))))

    os.makedirs("output", exist_ok=True)
    sub = pd.read_csv("input/sample_submission.csv")
    sub["TARGET"] = meta.predict_proba(Xt)[:, 1]
    sub.to_csv("output/submission_branch.csv", index=False)


if __name__ == "__main__":
    main()
