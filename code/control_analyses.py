"""Additional analyses (E45), LLM judge (points):

  1. tradition without people: LATAM gap on tradition entities after removing those that are people
     (Wikidata P31 = Q5), and on public figures, with and without Chile;
  2. matched comparison: LATAM gap within cells of category x decile of Spanish article length x decile of
     Spanish page views (coarsened exact matching; each region weighted to the pooled cell distribution);
  3. generation statistics by region: question and answer length, grounding triplets per question, lexical
     diversity of answers, and share of validated pairs from the regional audit;
  4. what the embedding predictor captures: R^2 of its out-of-fold predictions on language editions, page
     views, and article length (with category x region), and its within-cell correlation with the score after
     partialling out these variables.

Outputs: src/results/E45_*.csv;  Wikidata cache: src/cache/wikidata_p31.json
Usage:   python src/control_analyses.py
"""
import json
import time

import numpy as np
import pandas as pd
import requests
import statsmodels.formula.api as smf
from scipy import stats

from common import CACHE, MODEL_NAMES, RESULTS, complete_models, entity_scores, load

B, SEED = 1000, 13
REFS = ["Europe", "USA"]
UA = {"User-Agent": "CHOCLO-research/1.0 (benchmark analysis)"}


def p31(qids):
    path = CACHE / "wikidata_p31.json"
    have = json.loads(path.read_text()) if path.exists() else {}
    todo = [q for q in dict.fromkeys(qids) if isinstance(q, str) and q.startswith("Q") and q not in have]
    for i in range(0, len(todo), 50):
        chunk = todo[i:i + 50]
        for attempt in range(6):
            try:
                r = requests.get("https://www.wikidata.org/w/api.php", headers=UA, timeout=60, params=dict(
                    action="wbgetentities", ids="|".join(chunk), props="claims", format="json"))
                ents = r.json()["entities"]
                break
            except Exception:
                time.sleep(5 * (attempt + 1))
        else:
            continue
        for q, e in ents.items():
            have[q] = [c["mainsnak"].get("datavalue", {}).get("value", {}).get("id")
                       for c in e.get("claims", {}).get("P31", [])]
        if i % 2000 == 0:
            path.write_text(json.dumps(have))
            print(f"  wikidata {i + len(chunk):,}/{len(todo):,}", flush=True)
    path.write_text(json.dumps(have))
    return have


def boot_gap(e, rng, weights=None):
    """Entity-level LATAM gap (points) with an entity bootstrap; optional per-entity weights."""
    e = e.assign(w=1.0 if weights is None else weights)
    out = {}
    for ref in REFS:
        a, b = e[e.region == "LATAM"], e[e.region == ref]
        est = np.average(a.s, weights=a.w) - np.average(b.s, weights=b.w)
        bs = []
        for _ in range(B):
            ia, ib = rng.integers(0, len(a), len(a)), rng.integers(0, len(b), len(b))
            bs.append(np.average(a.s.values[ia], weights=a.w.values[ia]) - np.average(b.s.values[ib], weights=b.w.values[ib]))
        bs = np.array(bs)
        out[ref] = dict(gap=est, lo=np.quantile(bs, .025), hi=np.quantile(bs, .975),
                        p=min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())), n_latam=len(a), n_ref=len(b))
    return out


def subsets(es, cov, rng):
    tr = es[es.categoria.isin(["tradition", "public_figure"])].merge(cov[["entity_id", "qid"]], on="entity_id", how="left")
    claims = p31(tr.qid.dropna().unique())
    tr["person"] = tr.qid.map(lambda q: "Q5" in (claims.get(q) or []) if isinstance(q, str) else False)
    rows = []
    for m, g in tr.groupby("model"):
        specs = [("tradition, all", g[g.categoria == "tradition"]),
                 ("tradition, without people", g[(g.categoria == "tradition") & ~g.person]),
                 ("tradition, without people or Chile", g[(g.categoria == "tradition") & ~g.person & (g.pais != "Chile")]),
                 ("public figure, all", g[g.categoria == "public_figure"]),
                 ("public figure, without Chile", g[(g.categoria == "public_figure") & (g.pais != "Chile")])]
        for label, h in specs:
            for ref, x in boot_gap(h, rng).items():
                rows.append(dict(model=m, subset=label, reference=ref, **x))
    share = tr[tr.model == tr.model.iloc[0]].groupby(["categoria", "region"]).person.mean().unstack()
    return pd.DataFrame(rows), share


def matched(es, cov, rng):
    e = es.merge(cov[["entity_id", "length", "pageviews_60d"]], on="entity_id").dropna(subset=["length", "pageviews_60d"])
    rows = []
    for m, g in e.groupby("model"):
        g = g.copy()
        g["len_d"] = pd.qcut(np.log10(g.length + 1).rank(method="first"), 10, labels=False)
        g["pv_d"] = pd.qcut(np.log10(g.pageviews_60d + 1).rank(method="first"), 10, labels=False)
        g["cell"] = g.categoria + "|" + g.len_d.astype(str) + "|" + g.pv_d.astype(str)
        common = set.intersection(*[set(g[g.region == r].cell) for r in ["LATAM", "Europe", "USA"]])
        h = g[g.cell.isin(common)].copy()
        target = h.cell.value_counts(normalize=True)
        cnt = h.groupby(["region", "cell"]).size()
        h["w"] = [target[c] / cnt[(r, c)] for r, c in zip(h.region, h.cell)]
        for label, x, wt in [("category only (all entities)", g, None), ("matched cells", h, h.w.values)]:
            for ref, res in boot_gap(x, rng, wt).items():
                rows.append(dict(model=m, comparison=label, reference=ref, cells=len(common) if wt is not None else np.nan,
                                 share_latam_kept=(h.region == "LATAM").sum() / (g.region == "LATAM").sum(), **res))
    # category-only reference: standardize to pooled category distribution for comparability
    out = pd.DataFrame(rows)
    return out


def generation_stats(d):
    q = d.drop_duplicates(["entity_id", "pregunta"])
    words = lambda s: s.fillna("").str.split().str.len()
    q = q.assign(q_len=words(q.pregunta), a_len=words(q.respuesta))
    rows = []
    for r, g in q.groupby("region"):
        toks = [t for a in g.respuesta.fillna("").str.lower().str.split() for t in a]
        sample = toks[:200000]
        rows.append(dict(region=r, questions=len(g), question_words=g.q_len.mean(), answer_words=g.a_len.mean(),
                         answer_type_token_ratio=len(set(sample)) / max(len(sample), 1),
                         hard_share=(g.dificultad == "hard").mean()))
    st = pd.DataFrame(rows).set_index("region")
    tq = pd.read_csv(RESULTS / "E28_std_questions.csv.gz")
    g = tq[tq.grounded].groupby("region")
    st["grounded_share"] = tq.groupby("region").grounded.mean()
    st["triplets_per_grounded_question"] = g.n_grounding.mean()
    st["relations_per_grounded_question"] = g.n_relations.mean()
    v = RESULTS / "E18_validation_regions_by_region.csv"
    if v.exists():
        a = pd.read_csv(v)
        a = a[a.annotators == "all"].set_index("region")[["validation_rate", "ambiguity"]]
        st = st.join(a.add_prefix("audit_"))
    return st


def embedding_signal(es, cov):
    """Out-of-fold ridge predictions from contextual embeddings (as in the paper), then: how much of the
    prediction is explained by visibility variables, and does it still rank entities after partialling them out."""
    import re
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    emb = CACHE / "embeddings"
    meta = pd.read_csv(emb / "entities.csv")
    meta["name_key"] = meta.entidad.map(lambda s: re.sub(r"[^\w]+", " ", str(s).lower()).strip())
    F = np.load(emb / "contextual.npy")
    folds = list(GroupKFold(5).split(meta, groups=meta.name_key))
    T = es.pivot_table(index="entity_id", columns="model", values="score_gpt").reindex(meta.entity_id)
    c = cov.set_index("entity_id").reindex(meta.entity_id)
    base = pd.DataFrame(dict(group=(meta.region + "|" + meta.categoria).values,
                             ed=np.log10(c.sitelinks.values + 1), pv=np.log10(c.pageviews_60d.values + 1),
                             ln=np.log10(c.length.values + 1)))
    rows = []
    for m in T.columns:
        y = T[m].to_numpy()
        ok = ~np.isnan(y)
        pred = np.full(len(y), np.nan)
        for tr, te in folds:
            tr, te = tr[ok[tr]], te[ok[te]]
            pred[te] = Ridge(alpha=10.0).fit(F[tr], y[tr]).predict(F[te])
        x = base.assign(y=y, pred=pred).dropna()
        r2 = {}
        for label, f in [("category x region", "C(group)"), ("+ editions, page views, length", "C(group) + ed + pv + ln")]:
            r2[label] = smf.ols(f"pred ~ {f}", x).fit().rsquared
        ry = smf.ols("y ~ C(group) + ed + pv + ln", x).fit().resid
        rp = smf.ols("pred ~ C(group) + ed + pv + ln", x).fit().resid
        rg_y = smf.ols("y ~ C(group)", x).fit().resid
        rg_p = smf.ols("pred ~ C(group)", x).fit().resid
        rows.append(dict(model=m, n=len(x), r2_pred_on_group=r2["category x region"],
                         r2_pred_on_group_visibility=r2["+ editions, page views, length"],
                         rho_within_group=stats.spearmanr(rg_y, rg_p)[0],
                         rho_partial_visibility=stats.spearmanr(ry, rp)[0],
                         r2_score_on_group_visibility=smf.ols("y ~ C(group) + ed + pv + ln", x).fit().rsquared,
                         r2_score_on_group_visibility_pred=smf.ols("y ~ C(group) + ed + pv + ln + pred", x).fit().rsquared))
    return pd.DataFrame(rows)


def main():
    models, _ = complete_models(verbose=False)
    d = load(models)
    d["model"] = d.model.map(lambda m: MODEL_NAMES.get(m, m))
    es = entity_scores(d).assign(s=lambda x: 100 * x.score_gpt)
    cov = pd.read_csv(RESULTS / "E25_coverage_entities.csv")
    rng = np.random.default_rng(SEED)
    sub, share = subsets(es, cov, rng)
    sub.to_csv(RESULTS / "E45_subsets.csv", index=False)
    share.to_csv(RESULTS / "E45_person_share.csv")
    mt = matched(es, cov, rng)
    mt.to_csv(RESULTS / "E45_matched.csv", index=False)
    gs = generation_stats(d)
    gs.to_csv(RESULTS / "E45_generation_stats.csv")
    pd.set_option("display.width", 250)
    print(share.round(3))
    print(sub.assign(v=sub.gap.round(1).astype(str) + sub.p.lt(.05).map({True: "*", False: ""}))
          .pivot_table(index=["subset", "reference"], columns="model", values="v", aggfunc="first"))
    print(sub.groupby("subset")[["n_latam", "n_ref"]].first())
    print(mt.assign(v=mt.gap.round(1).astype(str) + mt.p.lt(.05).map({True: "*", False: ""}))
          .pivot_table(index=["comparison", "reference"], columns="model", values="v", aggfunc="first"))
    print(mt.groupby("comparison")[["cells", "share_latam_kept"]].first())
    print(gs.round(3).T)
    em = embedding_signal(es, cov)
    em.to_csv(RESULTS / "E45_embedding_signal.csv", index=False)
    print(em.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
