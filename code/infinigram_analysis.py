"""Does pre-training frequency explain the regional gap? (infini-gram counts, E40)

Entity-level analysis on the entities with counts (stratified sample): (1) counts by region and category;
(2) within-category Spearman correlation of log count with the entity-level LLM-judge score, next to page views
and language editions; (3) LATAM gap from entity-level OLS with category fixed effects, adding decile
indicators for page views, language editions, and corpus frequency (does frequency absorb the editions effect?).
Outputs: src/results/E43_freq_*.csv
Usage:   python src/infinigram_analysis.py [--index v4_olmo-mix-1124_llama]
"""
import argparse
import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from common import CACHE, RESULTS, complete_models, entity_scores, load
from infinigram_counts import variants


def counts(index):
    done = {}
    with open(CACHE / "infinigram" / f"{index}.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                done[r["q"]] = r["count"]
    ents = pd.read_csv(CACHE / "embeddings" / "entities.csv")[["entity_id", "entidad"]]
    ents["count"] = [sum(done[v] for v in variants(n)) if all(v in done for v in variants(n)) else np.nan for n in ents.entidad]
    ents = ents.dropna(subset=["count"])[["entity_id", "count"]]
    sample = RESULTS / f"E40_infinigram_{index}.csv"   # restrict to the stratified sample (other entities can share names)
    if sample.exists():
        ents = ents[ents.entity_id.isin(pd.read_csv(sample).entity_id)]
    return ents


def analyze(e, tag):
    one = e.drop_duplicates("entity_id")
    by = one.groupby("region").agg(entities=("entity_id", "size"), median_count=("count", "median"),
                                   zero_share=("count", lambda x: (x == 0).mean()), median_editions=("sitelinks", "median"))
    by_cat = one.groupby(["categoria", "region"])["count"].median().unstack()
    corr = []
    for (m, r), g in e.groupby(["model", "region"]):
        row = dict(model=m, region=r, n=len(g))
        for v in ["log_count", "log_pv", "log_sl"]:
            row[v] = np.nanmean([stats.spearmanr(h[v], h.score_gpt)[0] for _, h in g.groupby("categoria") if len(h) > 30])
        corr.append(row)
    corr = pd.DataFrame(corr)
    specs = [("category", ""), ("+ page views", " + C(pv_d)"), ("+ frequency", " + C(fq_d)"), ("+ editions", " + C(sl_d)"),
             ("+ editions + frequency", " + C(sl_d) + C(fq_d)"), ("+ all", " + C(pv_d) + C(sl_d) + C(fq_d)")]
    reg = []
    for m, g in e.groupby("model"):
        g = g.copy()
        for v, k in [("log_pv", "pv_d"), ("log_sl", "sl_d"), ("log_count", "fq_d")]:
            g[k] = pd.qcut(g[v].rank(method="first"), 10, labels=False)
        for label, extra in specs:
            f = smf.ols(f"I(100*score_gpt) ~ C(region, Treatment('LATAM')) + C(categoria){extra}", g).fit(cov_type="HC1")
            for ref in ["Europe", "USA"]:
                k = f"C(region, Treatment('LATAM'))[T.{ref}]"
                reg.append(dict(model=m, controls=label, reference=ref, gap=-f.params[k], p=f.pvalues[k], n=int(f.nobs)))
    reg = pd.DataFrame(reg)
    by.to_csv(RESULTS / f"E43_freq_by_region_{tag}.csv")
    by_cat.to_csv(RESULTS / f"E43_freq_by_category_{tag}.csv")
    corr.to_csv(RESULTS / f"E43_freq_spearman_{tag}.csv", index=False)
    reg.to_csv(RESULTS / f"E43_freq_gap_{tag}.csv", index=False)
    pd.set_option("display.width", 250)
    print("=====", tag); print(by.round(3).to_string())
    print(corr.groupby("region")[["log_count", "log_pv", "log_sl"]].mean().round(3).to_string())
    print(reg.assign(s=reg.gap.round(1).astype(str) + reg.p.lt(.05).map({True: "*", False: ""}))
          .pivot_table(index=["model", "reference"], columns="controls", values="s", aggfunc="first")[[l for l, _ in specs]].to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="v4_olmo-mix-1124_llama")
    args = ap.parse_args()
    c = counts(args.index)
    cov = pd.read_csv(RESULTS / "E25_coverage_entities.csv")[["entity_id", "pageviews_60d", "sitelinks", "length"]]
    names = pd.read_csv(CACHE / "embeddings" / "entities.csv")[["entity_id", "entidad"]]
    models, _ = complete_models(verbose=False)
    e = entity_scores(load(models)).merge(c, on="entity_id").merge(cov, on="entity_id").dropna().merge(names, on="entity_id")
    e["log_count"], e["log_pv"], e["log_sl"] = np.log10(e["count"] + 1), np.log10(e.pageviews_60d + 1), np.log10(e.sitelinks + 1)
    multi = e.entidad.str.replace(r"\(.*?\)", "", regex=True).str.split().str.len() >= 2
    analyze(e[multi], "multiword")   # main analysis: multi-word names are less ambiguous
    analyze(e, "all")


if __name__ == "__main__":
    main()
