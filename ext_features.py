"""Better EXT_SOURCE features + screen. Run: python ext_features.py (from this folder).
Imputation models use only non-target columns, so fitting on train+test is leak-free."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGR

from branch_models import SEED, load
from connections_scan import auc
from sklearn.model_selection import StratifiedKFold

EXT = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]


def add_ext(df):
    """Returns {block_name: DataFrame of new columns}, index-aligned with df."""
    ext = df[EXT]
    blocks = {}
    blocks["ext_pattern"] = pd.DataFrame({"ext_pattern": (ext.isna() * [1, 2, 4]).sum(1)})
    # impute each score from everything except the ext scores / target
    feats = [c for c in df.columns if c not in EXT + ["SK_ID_CURR", "TARGET"] and not c.startswith("ext_")]
    imp = pd.DataFrame(index=df.index)
    for c in EXT:
        known = ext[c].notna()
        m = HGR(max_iter=200, learning_rate=0.1, random_state=SEED, categorical_features="from_dtype")
        m.fit(df.loc[known, feats], ext.loc[known, c])
        imp[c + "_imp"] = ext[c].where(known, m.predict(df[feats]))
    imp["ext_mean_imp"], imp["ext_min_imp"] = imp.mean(1), imp.min(1)
    imp["ext_prod_imp"] = imp[[c + "_imp" for c in EXT]].prod(1)
    blocks["ext_imputed"] = imp
    blocks["ext_shape"] = pd.DataFrame({
        "ext_2m3": ext.EXT_SOURCE_2 - ext.EXT_SOURCE_3, "ext_2m1": ext.EXT_SOURCE_2 - ext.EXT_SOURCE_1,
        "ext_1m3": ext.EXT_SOURCE_1 - ext.EXT_SOURCE_3, "ext_std": ext.std(1),
        "ext_x_age": ext.mean(1) * df.age, "ext_x_credit_income": ext.mean(1) * df.credit_income})
    return blocks


def main():
    df, n = load()
    y = df.TARGET[:n].astype(int)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    base = [c for c in df.columns if c not in ("SK_ID_CURR", "TARGET")]
    blocks = add_ext(df)
    b = auc(df[base][:n], y, cv)
    print(f"baseline AUC={b:.4f}")
    for name, B in blocks.items():
        print(f"+{name:12s} {auc(pd.concat([df[base], B], axis=1)[:n], y, cv) - b:+.4f}")
    allx = pd.concat([df[base]] + list(blocks.values()), axis=1)
    print(f"+all blocks   {auc(allx[:n], y, cv) - b:+.4f}")


if __name__ == "__main__":
    main()
