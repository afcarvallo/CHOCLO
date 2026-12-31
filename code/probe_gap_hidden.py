"""Do the evaluated models' own hidden states reproduce the regional gap?

Same protocol as src/gpu_probe/probe_hidden.py (paper Table 5): ridge on the middle-layer hidden states (mean
pooling), features standardized on each training fold, alpha = 10 * dim / 3072, predictions clipped to [0, 1],
5-fold cross-validation grouped by entity name, targets = the model's own entity-level LLM-judge scores (Llama).
Run on the saved stratified sample of 12,600 entities (600 per region x category; src/gpu_probe/sample/).

Inputs: entity (entity-name tokens only, KEEN-style; no country or category), name ("Describe everything known about
X"), contextual (entity, category, and country). Baseline: page views alone (popularity, no region information).
For each predictor: R^2, and the LATAM gap (points) in observed vs. out-of-fold predicted scores, with an entity
bootstrap 95% CI for the predicted gap.

Output: src/results/E47_probe_gap_hidden.csv
Usage:  python src/probe_gap_hidden.py
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from common import RESULTS

HERE = Path(__file__).resolve().parent / "gpu_probe"
S, BUNDLE = HERE / "sample", HERE / "bundle"
SEED, B = 13, 1000
REFS = ["Europe", "USA"]


def ridge(F, y, tr, te):
    sc = StandardScaler().fit(F[tr])
    Xtr, Xte = sc.transform(F[tr]), sc.transform(F[te])
    return np.clip(Ridge(alpha=10.0 * Xtr.shape[1] / 3072).fit(Xtr, y[tr]).predict(Xte), 0, 1)


def gaps(region, v, rng=None):
    idx = {r: np.where(region == r)[0] for r in ["LATAM"] + REFS}
    if rng is None:
        return {ref: 100 * (v[idx["LATAM"]].mean() - v[idx[ref]].mean()) for ref in REFS}
    return {ref: 100 * (v[rng.choice(idx["LATAM"], len(idx["LATAM"]))].mean()
                        - v[rng.choice(idx[ref], len(idx[ref]))].mean()) for ref in REFS}


def main():
    ids = pd.read_csv(S / "entities_sample.csv").entity_id
    meta = pd.read_csv(BUNDLE / "entities.csv").set_index("entity_id").reindex(ids).reset_index()
    meta["name_key"] = meta.entidad.map(lambda s: re.sub(r"[^\w]+", " ", str(s).lower()).strip())
    T = pd.read_csv(BUNDLE / "targets_llama.csv").set_index("entity_id").reindex(ids)
    pv = np.log10(pd.read_csv(BUNDLE / "pageviews.csv").set_index("entity_id")
                  .reindex(ids).pageviews_60d.to_numpy(float) + 1)
    folds = list(GroupKFold(5).split(meta, groups=meta.name_key))
    rng = np.random.default_rng(SEED)
    rows = []
    for tag, model in [("gemma", "Gemma-3-4B"), ("qwen", "Qwen2.5-7B")]:
        y = T[model].to_numpy()
        ok = ~np.isnan(y) & ~np.isnan(pv)
        fk = [(tr[ok[tr]], te[ok[te]]) for tr, te in folds]
        preds = {}
        for inp in ["entity", "name", "contextual"]:
            F = np.load(S / f"{tag}_{inp}.npz")["x"].astype(np.float32)
            p = np.full(len(y), np.nan)
            for tr, te in fk:
                p[te] = ridge(F, y, tr, te)
            preds[f"hidden states ({inp})"] = p
        p = np.full(len(y), np.nan)
        for tr, te in fk:
            p[te] = np.clip(HistGradientBoostingRegressor(max_iter=300, random_state=SEED)
                            .fit(pv[tr, None], y[tr]).predict(pv[te, None]), 0, 1)
        preds["page views only"] = p
        region = meta.region.to_numpy()[ok]
        obs = gaps(region, y[ok])
        for name, p in preds.items():
            yt, pt = y[ok], p[ok]
            r2 = 1 - ((yt - pt) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()
            g = gaps(region, pt)
            bs = pd.DataFrame([gaps(region, pt, rng) for _ in range(B)])
            for ref in REFS:
                rows.append(dict(model=model, predictor=name, reference=ref, n=int(ok.sum()), r2=r2,
                                 observed_gap=obs[ref], predicted_gap=g[ref],
                                 predicted_lo=bs[ref].quantile(.025), predicted_hi=bs[ref].quantile(.975),
                                 share_reproduced=g[ref] / obs[ref]))
            print(model, name, "done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "E47_probe_gap_hidden.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
