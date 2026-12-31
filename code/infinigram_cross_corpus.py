"""Cross-corpus check of the pre-training frequency proxy: infini-gram counts of the same entity names in OLMo-mix-1124
(main), Dolma v1.7, and RedPajama, on the stratified sample of 600 entities per region x category (the same entities as the
OLMo analysis).

Analyses (multi-word names as the main set, all names as robustness):
  1. rank agreement of entity counts between corpora (Spearman of log counts), overall and by region;
  2. median count and share of zero counts by region in each corpus;
  3. LATAM gap (entity-level OLS, category fixed effects) with and without frequency deciles from each corpus.

Outputs: src/results/E44_cross_{agreement,by_region,gap}.csv
Usage:   python src/infinigram_cross_corpus.py
"""
import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from common import CACHE, MODEL_NAMES, RESULTS, complete_models, entity_scores, load
from infinigram_counts import variants

CORPORA = {"v4_olmo-mix-1124_llama": "OLMo-mix-1124", "v4_dolma-v1_7_llama": "Dolma v1.7",
           "v4_rpj_llama_s4": "RedPajama"}
PER_CELL, SEED = 600, 13


def cached(index):
    p = CACHE / "infinigram" / f"{index}.jsonl"
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return {r["q"]: r["count"] for r in map(json.loads, f) if r.get("count") is not None}


def main():
    ents = pd.read_csv(CACHE / "embeddings" / "entities.csv")[["entity_id", "region", "categoria", "entidad"]]
    ents = ents.groupby(["region", "categoria"], group_keys=False).apply(
        lambda g: g.sample(min(len(g), PER_CELL), random_state=SEED)).reset_index(drop=True)
    for idx, name in CORPORA.items():
        done = cached(idx)
        ents[name] = [sum(done[v] for v in variants(n)) if all(v in done for v in variants(n)) else np.nan
                      for n in ents.entidad]
    names = [n for n in CORPORA.values() if ents[n].notna().any()]
    ents = ents.dropna(subset=names)
    ents["multiword"] = ents.entidad.str.replace(r"\(.*?\)", "", regex=True).str.split().str.len() >= 2
    print(f"entities with counts in {names}: {len(ents):,} (multi-word {ents.multiword.sum():,})")

    agree, by_region, gaps = [], [], []
    cov = pd.read_csv(RESULTS / "E25_coverage_entities.csv")[["entity_id", "sitelinks"]]
    models, _ = complete_models(verbose=False)
    sc = entity_scores(load(models))[["model", "entity_id", "score_gpt"]]
    for tag, sub in [("multiword", ents[ents.multiword]), ("all", ents)]:
        logs = np.log10(sub[names] + 1)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                for r, g in [("all", logs)] + [(r, logs[sub.region == r]) for r in ["LATAM", "Europe", "USA"]]:
                    agree.append(dict(names=tag, a=a, b=b, region=r, n=len(g), spearman=stats.spearmanr(g[a], g[b])[0]))
        for n in names:
            for r, g in sub.groupby("region"):
                by_region.append(dict(names=tag, corpus=n, region=r, entities=len(g), median=g[n].median(),
                                      zero_share=(g[n] == 0).mean()))
        e = sc.merge(sub, on="entity_id").merge(cov, on="entity_id").dropna(subset=["sitelinks"])
        for m, g in e.groupby("model"):
            g = g.copy()
            g["sl_d"] = pd.qcut(np.log10(g.sitelinks + 1).rank(method="first"), 10, labels=False)
            specs = [("category", "", None)] + [(f"+ frequency ({n})", " + C(fq_d)", n) for n in names] + \
                    [(f"+ editions + frequency ({n})", " + C(sl_d) + C(fq_d)", n) for n in names]
            for label, extra, n in specs:
                if n:
                    g["fq_d"] = pd.qcut(np.log10(g[n] + 1).rank(method="first"), 10, labels=False)
                f = smf.ols(f"I(100*score_gpt) ~ C(region, Treatment('LATAM')) + C(categoria){extra}", g).fit(cov_type="HC1")
                for ref in ["Europe", "USA"]:
                    k = f"C(region, Treatment('LATAM'))[T.{ref}]"
                    gaps.append(dict(names=tag, model=MODEL_NAMES.get(m, m), controls=label, reference=ref,
                                     gap=-f.params[k], p=f.pvalues[k], n=int(f.nobs)))
    agree, by_region, gaps = map(pd.DataFrame, [agree, by_region, gaps])
    agree.to_csv(RESULTS / "E44_cross_agreement.csv", index=False)
    by_region.to_csv(RESULTS / "E44_cross_by_region.csv", index=False)
    gaps.to_csv(RESULTS / "E44_cross_gap.csv", index=False)
    pd.set_option("display.width", 250)
    print(agree.pivot_table(index=["names", "a", "b"], columns="region", values="spearman").round(3).to_string())
    print(by_region.pivot_table(index=["names", "corpus"], columns="region", values=["median", "zero_share"]).round(2).to_string())
    print(gaps.assign(s=gaps.gap.round(1).astype(str) + gaps.p.lt(.05).map({True: "*", False: ""}))
          .pivot_table(index=["names", "model", "reference"], columns="controls", values="s", aggfunc="first").to_string())


if __name__ == "__main__":
    main()
