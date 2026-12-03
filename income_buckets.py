"""Income-pattern buckets for employment columns. Run: python income_buckets.py
Rules are fixed a priori (domain logic), not tuned on default rates."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

CONS, VAR, INC, UNK = "consistent", "variable_pay", "inconsistent", "unknown"
TENURE_YEARS = 3  # fixed threshold for Laborers, not tuned

INC_TYPE = {"Pensioner": CONS, "State servant": CONS,
            "Unemployed": INC, "Student": INC, "Maternity leave": INC}
OCC = {
    **dict.fromkeys(["Accountants", "Managers", "Core staff", "High skill tech staff",
                     "Medicine staff", "IT staff", "HR staff", "Secretaries"], CONS),
    # commission + variable hours merged
    **dict.fromkeys(["Sales staff", "Realty agents", "Waiters/barmen staff", "Cooking staff",
                     "Cleaning staff", "Security staff", "Drivers", "Private service staff"], VAR),
    **dict.fromkeys(["Laborers", "Low-skill Laborers"], INC),
}
BUSINESS = {"Business Entity Type 1", "Business Entity Type 2", "Business Entity Type 3"}


def org_bucket(o):
    if o == "XNA":
        return UNK
    if o == "Self-employed":
        return INC
    if o in ("Realtor", "Insurance", "Advertising", "Restaurant", "Hotel", "Cleaning",
             "Security", "Mobile") or o.startswith("Transport"):
        return VAR
    if o in ("Construction", "Agriculture") or o.startswith(("Trade", "Industry")):
        return INC
    if o in BUSINESS or o in ("Other", "Services"):
        return UNK
    return CONS


def bucket(r, tenure_split, income_split):
    b = INC_TYPE.get(r.NAME_INCOME_TYPE)
    if b:
        return b
    occ = r.OCCUPATION_TYPE
    if tenure_split and occ in ("Laborers", "Low-skill Laborers") and pd.notna(r.tenure):
        return CONS if r.tenure >= TENURE_YEARS else INC
    if occ in OCC:
        return OCC[occ]
    # occupation is "Other": fall back to organization
    if income_split and r.ORGANIZATION_TYPE in BUSINESS:
        return VAR if r.NAME_INCOME_TYPE == "Commercial associate" else CONS
    return org_bucket(r.ORGANIZATION_TYPE)


def main():
    tr = pd.read_csv("input/train.csv")
    tr["tenure"] = (-tr.DAYS_EMPLOYED.where(tr.DAYS_EMPLOYED != 365243)) / 365
    y = tr.TARGET
    v = {
        "v1 merged": [bucket(r, False, False) for r in tr.itertuples()],
        "v2 +tenure": [bucket(r, True, False) for r in tr.itertuples()],
        "v3 +tenure+income": [bucket(r, True, True) for r in tr.itertuples()],
    }
    for k, col in v.items():
        tr[k] = col
        print(f"\n== {k}")
        print(tr.groupby(k).TARGET.agg(["size", "mean"]).round(3).sort_values("mean").to_string())

    print("\n== Diagnostics (default rate)")
    lab = tr[tr.OCCUPATION_TYPE.isin(["Laborers", "Low-skill Laborers"]) & ~tr.NAME_INCOME_TYPE.isin(INC_TYPE)]
    print("Laborers by tenure >= %dy:" % TENURE_YEARS)
    print(lab.groupby(lab.tenure >= TENURE_YEARS).TARGET.agg(["size", "mean"]).round(3).to_string())
    be = tr[(tr.OCCUPATION_TYPE == "Other") & tr.ORGANIZATION_TYPE.isin(BUSINESS)]
    print("Business Entity (occupation Other) by income type:")
    print(be.groupby("NAME_INCOME_TYPE").TARGET.agg(["size", "mean"]).round(3).to_string())
    s = tr[tr.OCCUPATION_TYPE == "Sales staff"]
    print("Sales staff by income type:")
    print(s.groupby("NAME_INCOME_TYPE").TARGET.agg(["size", "mean"]).round(3).to_string())

    print("\n== 5-fold CV AUC (logistic on one-hot, bucket-only)")
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    sets = {k: pd.get_dummies(tr[k]) for k in v}
    sets["raw: income+occupation+org (85 labels)"] = pd.get_dummies(
        tr[["NAME_INCOME_TYPE", "OCCUPATION_TYPE", "ORGANIZATION_TYPE"]])
    for k, X in sets.items():
        auc = cross_val_score(LogisticRegression(max_iter=1000), X, y, cv=cv, scoring="roc_auc").mean()
        print(f"{k:42s} {X.shape[1]:3d} cols  AUC={auc:.4f}")


if __name__ == "__main__":
    main()
