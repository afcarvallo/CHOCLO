"""Category-level and composition-standardized LATAM gaps without Chile (LLM judge, points).

Gaps are question-level means; 95% CIs from an entity-clustered bootstrap (1,000 resamples). The standardized
total reweights each region's category means to the pooled category distribution of questions (as in Table 2).
Output: src/results/E33_chile_category_gaps.csv
Usage:  python src/chile_category.py
"""
import numpy as np
import pandas as pd

from common import MODEL_NAMES, RESULTS, complete_models, load

B, SEED = 1000, 13


def main():
    models, _ = complete_models(verbose=False)
    d = load(models)
    d = d[~((d.region == "LATAM") & (d.pais == "Chile"))].copy()
    d["s"] = 100 * d.score_gpt
    w = d[d.model == d.model.iloc[0]].categoria.value_counts(normalize=True)
    rng = np.random.default_rng(SEED)
    rows = []
    for m, g in d.groupby("model"):
        cell = g.groupby(["entity_id", "region", "categoria"]).s.agg(["sum", "size"]).reset_index()
        ents = cell.entity_id.unique()
        cell["i"] = cell.entity_id.map({e: i for i, e in enumerate(ents)})

        def stat(wt):
            c = cell.assign(S=cell["sum"] * wt[cell.i.values], N=cell["size"] * wt[cell.i.values])
            mean = c.groupby(["categoria", "region"])[["S", "N"]].sum().pipe(lambda t: t.S / t.N).unstack()
            out = {}
            for ref in ["Europe", "USA"]:
                for cat in mean.index:
                    out[f"{cat}|{ref}"] = mean.loc[cat, "LATAM"] - mean.loc[cat, ref]
                std = (mean.mul(w, axis=0)).sum()
                out[f"standardized|{ref}"] = std["LATAM"] - std[ref]
            return out

        est = stat(np.ones(len(ents)))
        boots = pd.DataFrame([stat(rng.multinomial(len(ents), np.full(len(ents), 1 / len(ents))).astype(float)) for _ in range(B)])
        for k, v in est.items():
            cat, ref = k.split("|")
            lo, hi = boots[k].quantile([0.025, 0.975])
            p = min(1.0, 2 * min((boots[k] <= 0).mean(), (boots[k] >= 0).mean()))
            rows.append(dict(model=MODEL_NAMES.get(m, m), category=cat, reference=ref, gap=v, lo=lo, hi=hi, p=p))
        print(m, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "E33_chile_category_gaps.csv", index=False)
    print(out.pivot_table(index=["category"], columns=["reference", "model"], values="gap").round(1).to_string())


if __name__ == "__main__":
    main()
