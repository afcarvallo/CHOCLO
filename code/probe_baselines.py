"""Stronger non-representational baselines for the entity-level predictor (Table 6).

Same targets and 5-fold CV grouped by entity name as probe.py. Gradient-boosted regressors on
category x region indicators plus (a) page views, (b) coverage (language editions, article length),
(c) name surface features (characters, tokens), and (d) all of them, compared with the ridge on embeddings.
Output: src/results/E34_probe_baselines.csv
Usage:  python src/probe_baselines.py
"""
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from common import CACHE, RESULTS
from probe import targets, within_group_spearman

SEED = 13


def main():
    meta = pd.read_csv(CACHE / "embeddings" / "entities.csv")
    meta["group"] = meta.region + "|" + meta.categoria
    meta["name_key"] = meta.entidad.map(lambda s: re.sub(r"[^\w]+", " ", str(s).lower()).strip())
    cov = pd.read_csv(RESULTS / "E25_coverage_entities.csv").set_index("entity_id").reindex(meta.entity_id)
    feats = pd.DataFrame({"pv": np.log10(cov.pageviews_60d.to_numpy(float) + 1),
                          "editions": np.log10(cov.sitelinks.to_numpy(float) + 1),
                          "length": np.log10(cov.length.to_numpy(float) + 1),
                          "chars": meta.entidad.astype(str).str.len().to_numpy(float),
                          "tokens": meta.entidad.astype(str).str.split().str.len().to_numpy(float)})
    G = pd.get_dummies(meta.group).to_numpy(float)
    sets = {"page views": ["pv"], "coverage": ["editions", "length"], "name surface": ["chars", "tokens"],
            "page views + coverage + name": ["pv", "editions", "length", "chars", "tokens"]}
    T = targets().reindex(meta.entity_id)
    folds = list(GroupKFold(5).split(meta, groups=meta.name_key))
    groups = meta.group.to_numpy()
    rows = []
    for model in T.columns:
        y = T[model].to_numpy()
        ok = ~np.isnan(y)
        gm = np.full(len(y), np.nan)
        for tr, te in folds:
            tr, te = tr[ok[tr]], te[ok[te]]
            gm[te] = pd.Series(groups[te]).map(pd.Series(y[tr]).groupby(groups[tr]).mean()).to_numpy()
        for name, cols in sets.items():
            X = np.hstack([G, feats[cols].to_numpy()])
            pred = np.full(len(y), np.nan)
            for tr, te in folds:
                tr, te = tr[ok[tr]], te[ok[te]]
                pred[te] = np.clip(HistGradientBoostingRegressor(max_iter=300, random_state=SEED).fit(X[tr], y[tr]).predict(X[te]), 0, 1)
            m = ok & ~np.isnan(pred)
            r2 = 1 - ((y[m] - pred[m]) ** 2).sum() / ((y[m] - y[m].mean()) ** 2).sum()
            rows.append(dict(model=model, predictor=f"{name} + cat.x reg. (GBM)", r2=r2,
                             within_group_spearman=within_group_spearman(y[m], pred[m], groups[m], gm[m])))
            print(model, name, round(r2, 3), flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "E34_probe_baselines.csv", index=False)
    print(pd.DataFrame(rows).pivot(index="predictor", columns="model", values="r2").round(3))


if __name__ == "__main__":
    main()
