"""Wikipedia coverage of each CHOCLO entity, and the regional gap controlling for it.

Coverage measures, for the Spanish Wikipedia article matched in E13 (exact title):
  * article length (bytes, MediaWiki API, prop=info);
  * Wikidata sitelinks: number of Wikipedia language editions with an article on the entity.
Analysis: coverage by region, within-category Spearman correlations with entity-level scores,
and the LATAM gap from entity-level OLS with category, page-view, and coverage controls.

Outputs: src/results/E25_coverage_*.csv   (cache: src/cache/wiki_coverage/, resumable)
Usage:   python src/wiki_coverage.py
"""
import json
import re
import time

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from common import CACHE, RESULTS, complete_models, entity_scores, load
from pageviews import API, get

WD = "https://www.wikidata.org/w/api.php"
OUT = CACHE / "wiki_coverage"
NON_WIKIPEDIA = {"commonswiki", "specieswiki", "metawiki", "mediawikiwiki", "wikidatawiki", "sourceswiki",
                 "incubatorwiki", "outreachwiki", "wikimaniawiki", "foundationwiki", "wikifunctionswiki"}


def fetch_info(titles):
    path = OUT / "info.json"
    info = json.loads(path.read_text()) if path.exists() else {}
    todo = [t for t in titles if t not in info]
    print("article info:", len(info), "cached,", len(todo), "to fetch", flush=True)
    for i in range(0, len(todo), 50):
        batch = todo[i:i + 50]
        d = get(API, method="POST", action="query", titles="|".join(batch), prop="info|pageprops",
                ppprop="wikibase_item", format="json", formatversion=2, maxlag=5) or {}
        q = d.get("query", {})
        norm = {n["from"]: n["to"] for n in q.get("normalized", [])}
        pages = {p["title"]: p for p in q.get("pages", [])}
        for t in batch:
            p = pages.get(norm.get(t, t), {})
            info[t] = dict(length=p.get("length"), qid=p.get("pageprops", {}).get("wikibase_item"))
        time.sleep(0.2)
        if (i // 50) % 40 == 0:
            path.write_text(json.dumps(info, ensure_ascii=False))
            print(f"  info {i}/{len(todo)}", flush=True)
    path.write_text(json.dumps(info, ensure_ascii=False))
    return info


def fetch_sitelinks(qids):
    path = OUT / "sitelinks.json"
    sl = json.loads(path.read_text()) if path.exists() else {}
    todo = [q for q in qids if q not in sl]
    print("sitelinks:", len(sl), "cached,", len(todo), "to fetch", flush=True)
    for i in range(0, len(todo), 50):
        batch = todo[i:i + 50]
        # Read-only request: no maxlag (Wikidata's query-service lag would otherwise block it), one at a time.
        d = get(WD, method="POST", action="wbgetentities", ids="|".join(batch), props="sitelinks",
                format="json") or {}
        for q in batch:
            links = (d.get("entities", {}).get(q) or {}).get("sitelinks", {})
            sl[q] = sum(1 for k in links if re.fullmatch(r"[a-z_]+wiki", k) and k not in NON_WIKIPEDIA)
        time.sleep(0.3)
        if (i // 50) % 40 == 0:
            path.write_text(json.dumps(sl))
            print(f"  sitelinks {i}/{len(todo)}", flush=True)
    path.write_text(json.dumps(sl))
    return sl


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pv = pd.read_csv(RESULTS / "E13_pageviews.csv")
    pv = pv[pv.match == "exact"]
    titles = sorted(pv.wiki_title.dropna().unique())
    info = fetch_info(titles)
    qids = sorted({v["qid"] for v in info.values() if v.get("qid")})
    sl = fetch_sitelinks(qids)

    pv["length"] = pv.wiki_title.map(lambda t: info.get(t, {}).get("length"))
    pv["qid"] = pv.wiki_title.map(lambda t: info.get(t, {}).get("qid"))
    pv["sitelinks"] = pv.qid.map(sl)
    cov_ent = pv[["entity_id", "region", "categoria", "wiki_title", "qid", "length", "sitelinks", "pageviews_60d"]]
    cov_ent.to_csv(RESULTS / "E25_coverage_entities.csv", index=False)

    by_region = cov_ent.groupby("region").agg(
        entities=("entity_id", "size"), with_length=("length", lambda s: s.notna().mean()),
        with_sitelinks=("sitelinks", lambda s: s.notna().mean()), median_length=("length", "median"),
        median_sitelinks=("sitelinks", "median"), only_spanish=("sitelinks", lambda s: (s == 1).mean()))
    by_cat = cov_ent.groupby(["categoria", "region"])[["length", "sitelinks"]].median().unstack()
    by_region.reset_index().to_csv(RESULTS / "E25_coverage_by_region.csv", index=False)
    by_cat.to_csv(RESULTS / "E25_coverage_by_category.csv")

    models, _ = complete_models(verbose=False)
    e = entity_scores(load(models)).merge(cov_ent.drop(columns=["region", "categoria"]), on="entity_id", how="inner")
    e = e.dropna(subset=["length", "sitelinks", "pageviews_60d", "score_gpt"])
    e["log_len"], e["log_sl"], e["log_pv"] = np.log10(e.length), np.log10(e.sitelinks + 1), np.log10(e.pageviews_60d + 1)

    corr = []
    for (model, region), g in list(e.groupby(["model", "region"])) + [((m, "All"), g) for m, g in e.groupby("model")]:
        row = dict(model=model, region=region, n=len(g))
        for v in ["log_len", "log_sl", "log_pv"]:
            row[f"{v}_within_category"] = np.nanmean([stats.spearmanr(h[v], h.score_gpt)[0]
                                                      for _, h in g.groupby("categoria") if len(h) > 30])
        corr.append(row)
    pd.DataFrame(corr).to_csv(RESULTS / "E25_coverage_spearman.csv", index=False)

    reg = []
    specs = [("category", ""),
             ("category + page views", " + C(pv_d)"),
             ("category + coverage", " + C(len_d) + C(sl_d)"),
             ("category + page views + coverage", " + C(pv_d) + C(len_d) + C(sl_d)")]
    for model, g in e.groupby("model"):
        g = g.copy()
        for v, k in [("log_pv", "pv_d"), ("log_len", "len_d"), ("log_sl", "sl_d")]:
            g[k] = pd.qcut(g[v].rank(method="first"), 10, labels=False)
        for label, extra in specs:
            m = smf.ols("score_gpt ~ C(region, Treatment('LATAM')) + C(categoria)" + extra, data=g).fit(cov_type="HC1")
            for ref in ["Europe", "USA"]:
                k = f"C(region, Treatment('LATAM'))[T.{ref}]"
                lo, hi = m.conf_int().loc[k]
                reg.append(dict(model=model, controls=label, comparison=f"LATAM-{ref}", gap=-100 * m.params[k],
                                ci_lo=-100 * hi, ci_hi=-100 * lo, p=m.pvalues[k], n=int(m.nobs)))
    reg = pd.DataFrame(reg)
    reg.to_csv(RESULTS / "E25_coverage_gap.csv", index=False)
    print(by_region.round(3).to_string())
    print(pd.DataFrame(corr).query("region == 'All'").round(3).to_string(index=False))
    print(reg.pivot_table(index=["model", "comparison"], columns="controls", values="gap").round(2).to_string())


if __name__ == "__main__":
    main()
