"""Comparison of the stored full-benchmark judge (GPT-5-mini) with the open-weight Llama-3.3-70B judge run on
the whole benchmark (llama_full_judge.py) and with human ratings. Llama does not replace the main judge; it is a
reproducible comparison.

Analyses (LLM-judge points, x100):
  1. agreement between judges: Spearman/Pearson and mean levels, overall and by region, model, category, difficulty;
  2. regional gaps under each judge: raw, composition-standardized (pooled category weights), and
     regression-adjusted (question-level OLS with category and difficulty, entity-clustered errors);
  3. category-level gaps under each judge and their correlation;
  4. question types (single-relation / compositional / two-hop, E27 triplets) under each judge;
  5. popularity and coverage: entity-level OLS gaps with page-view and coverage deciles under each judge;
  6. humans: agreement of the stored judge, Llama (full run), and the current GPT-5-mini with the 120
     human-rated answers (mean of three annotators and leave-one-out), and regional deviation from humans.

Works on partial Llama results (analyses use the answers scored so far).
Outputs: src/results/E37_judges_*.csv
Usage:   python src/judge_comparison.py
"""
import hashlib
import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from common import CACHE, MODEL_NAMES, RESULTS, complete_models, load

B, SEED = 500, 13
REFS = ["Europe", "USA"]
JUDGES = {"score_gpt_stored": "GPT-5-mini (stored)", "score_llama": "Llama-3.3-70B"}


def jid(model, region, entity_id, pregunta):
    return hashlib.md5(f"{model}|{region}|{entity_id}|{pregunta}".encode()).hexdigest()


def load_with_llama(models=None):
    """Benchmark answers with the stored judge score and the Llama score (NaN where not yet scored)."""
    if models is None:
        models, _ = complete_models(verbose=False)
    d = load(models)
    full = RESULTS / "E36_llama_full_scores.csv.gz"
    if full.exists():
        s = pd.read_csv(full)
        return d.merge(s, on=["model", "region", "entity_id", "pregunta"], how="left")
    from openai_eval import parse_score
    path = CACHE / "openrouter" / "llama_full.jsonl"
    with open(path) as f:
        sc = {r["id"]: parse_score(r["text"]) for r in map(json.loads, f) if r.get("text") is not None}
    d["score_llama"] = [sc.get(jid(*t)) for t in zip(d.model, d.region, d.entity_id, d.pregunta)]
    d["score_llama"] = d.score_llama.astype(float)
    return d


def agreement(x):
    rows = []
    for by in [None, "region", "model", "categoria", "dificultad"]:
        groups = [("all", x)] if by is None else list(x.groupby(by))
        for k, g in groups:
            rows.append(dict(by=by or "all", group=MODEL_NAMES.get(k, k), n=len(g),
                             spearman=stats.spearmanr(g.score_gpt_stored, g.score_llama)[0],
                             pearson=np.corrcoef(g.score_gpt_stored, g.score_llama)[0, 1],
                             mean_stored=100 * g.score_gpt_stored.mean(), mean_llama=100 * g.score_llama.mean()))
    return pd.DataFrame(rows)


def boot_gaps(g, col, w, rng):
    """Raw and standardized LATAM gaps with an entity-clustered bootstrap, plus category gaps."""
    g = g.assign(s=100 * g[col])
    cell = g.groupby(["entity_id", "region", "categoria"]).s.agg(["sum", "size"]).reset_index()
    ents = cell.entity_id.unique()
    cell["i"] = cell.entity_id.map({e: i for i, e in enumerate(ents)})

    def stat(wt):
        c = cell.assign(S=cell["sum"] * wt[cell.i.values], N=cell["size"] * wt[cell.i.values])
        reg = c.groupby("region")[["S", "N"]].sum().pipe(lambda t: t.S / t.N)
        cat = c.groupby(["categoria", "region"])[["S", "N"]].sum().pipe(lambda t: t.S / t.N).unstack()
        std = cat.mul(w, axis=0).sum()
        out = {}
        for ref in REFS:
            out[f"raw|{ref}"] = reg["LATAM"] - reg[ref]
            out[f"standardized|{ref}"] = std["LATAM"] - std[ref]
            for k in cat.index:
                out[f"cat:{k}|{ref}"] = cat.loc[k, "LATAM"] - cat.loc[k, ref]
        return out

    est = stat(np.ones(len(ents)))
    boots = pd.DataFrame([stat(rng.multinomial(len(ents), np.full(len(ents), 1 / len(ents))).astype(float))
                          for _ in range(B)])
    rows = []
    for k, v in est.items():
        kind, ref = k.split("|")
        lo, hi = boots[k].quantile([0.025, 0.975])
        rows.append(dict(kind=kind, reference=ref, gap=v, lo=lo, hi=hi,
                         p=min(1.0, 2 * min((boots[k] <= 0).mean(), (boots[k] >= 0).mean()))))
    return rows


def regression_gap(g, col):
    g = g.assign(s=100 * g[col]).reset_index(drop=True)
    f = smf.ols("s ~ C(region, Treatment('LATAM')) + C(categoria) + C(dificultad)", g).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(g.entity_id)[0]})
    rows = []
    for ref in REFS:
        k = f"C(region, Treatment('LATAM'))[T.{ref}]"
        lo, hi = f.conf_int().loc[k]
        rows.append(dict(kind="regression", reference=ref, gap=-f.params[k], lo=-hi, hi=-lo, p=f.pvalues[k]))
    return rows


def gaps(x):
    rng = np.random.default_rng(SEED)
    w = x[x.model == x.model.iloc[0]].categoria.value_counts(normalize=True)
    rows = []
    for col, jname in JUDGES.items():
        for m, g in x.groupby("model"):
            for r in boot_gaps(g, col, w, rng) + regression_gap(g, col):
                rows.append(dict(judge=jname, model=MODEL_NAMES.get(m, m), **r))
            print("gaps", jname, m, flush=True)
    return pd.DataFrame(rows)


def question_types(x):
    from multihop_models import gaps_by_type
    q = RESULTS / "E27_v2_questions.csv.gz"
    if not q.exists():
        return pd.DataFrame()
    qt = pd.read_csv(q)
    qt = qt[qt.grounded & qt.type.isin(["single", "multi", "bridge"])][["entity_id", "pregunta", "type"]]
    out = []
    for col, jname in JUDGES.items():
        t = gaps_by_type(x.assign(score_gpt=x[col]), qt, b=500)
        out.append(t.assign(judge=jname))
    return pd.concat(out)


def popularity(x):
    cov = pd.read_csv(RESULTS / "E25_coverage_entities.csv")[["entity_id", "pageviews_60d", "length", "sitelinks"]]
    e = x.groupby(["model", "region", "categoria", "entity_id"])[list(JUDGES)].mean().reset_index().merge(cov, on="entity_id")
    e = e.dropna(subset=["pageviews_60d", "length", "sitelinks"])
    rows = []
    for m, g in e.groupby("model"):
        g = g.copy()
        for v, k in [("pageviews_60d", "pv_d"), ("length", "len_d"), ("sitelinks", "sl_d")]:
            g[k] = pd.qcut(np.log10(g[v] + 1).rank(method="first"), 10, labels=False)
        for col, jname in JUDGES.items():
            for label, extra in [("category", ""), ("category + page views", " + C(pv_d)"),
                                 ("category + page views + coverage", " + C(pv_d) + C(len_d) + C(sl_d)")]:
                f = smf.ols(f"I(100*{col}) ~ C(region, Treatment('LATAM')) + C(categoria)" + extra, g).fit(cov_type="HC1")
                for ref in REFS:
                    k = f"C(region, Treatment('LATAM'))[T.{ref}]"
                    rows.append(dict(judge=jname, model=MODEL_NAMES.get(m, m), controls=label, reference=ref,
                                     gap=-f.params[k], p=f.pvalues[k]))
    return pd.DataFrame(rows)


def humans(x):
    from human_judge_agreement import load as load_human
    h, _ = load_human()
    sample = pd.read_csv(RESULTS / "annotation" / "judge_human_agreement_sample.csv")[["item_id", "entidad", "pregunta"]]
    key = pd.read_csv(RESULTS / "annotation" / "judge_human_agreement_key.csv")[["item_id", "model"]]
    items = sample.merge(key, on="item_id")
    ll = x[["model", "entidad", "pregunta", "score_llama"]].drop_duplicates(["model", "entidad", "pregunta"])
    items = items.merge(ll, on=["model", "entidad", "pregunta"], how="left")
    hi = h.groupby(["item_id", "region", "score_gpt"], as_index=False).score.mean().merge(
        items[["item_id", "score_llama"]], on="item_id")
    cur = RESULTS / "E35_current_judge_humans.csv"
    cur_path = CACHE / "openai" / "judge_current_gpt-5-mini_humans.jsonl"
    if cur_path.exists():
        from openai_eval import parse_score, read
        j = read(cur_path)
        j["item_id"] = j.id.str.split("|").str[1].astype(int)
        hi = hi.merge(j.assign(score_current=j.text.map(parse_score))[["item_id", "score_current"]], on="item_id", how="left")
    wide = h.pivot_table(index="item_id", columns="annotator", values="score").reindex(hi.item_id)
    ann = list(wide.columns)
    judges = {"stored GPT-5-mini": "score_gpt", "Llama-3.3-70B (full run)": "score_llama",
              "current GPT-5-mini": "score_current"}
    rows = []
    loo_h = np.mean([stats.spearmanr(wide[a], wide[[b for b in ann if b != a]].mean(axis=1), nan_policy="omit")[0] for a in ann])
    rows.append(dict(rater="held-out human", n=len(hi), rho_mean3=np.nan, rho_loo=loo_h, mean=100 * hi.score.mean(),
                     region_dev_kruskal_p=np.nan))
    for name, col in judges.items():
        if col not in hi or hi[col].isna().all():
            continue
        g = hi.dropna(subset=[col])
        loo = np.mean([stats.spearmanr(g[col], wide.loc[g.item_id, [b for b in ann if b != a]].mean(axis=1))[0] for a in ann])
        dev = [(r[col] - r.score).values for _, r in g.groupby("region")]
        rows.append(dict(rater=name, n=len(g), rho_mean3=stats.spearmanr(g.score, g[col])[0], rho_loo=loo,
                         mean=100 * g[col].mean(), region_dev_kruskal_p=stats.kruskal(*dev).pvalue))
    return pd.DataFrame(rows)


def main():
    d = load_with_llama()
    x = d.dropna(subset=["score_gpt_stored", "score_llama"]).copy()
    print(f"answers with both judges: {len(x):,} of {len(d):,}", flush=True)
    out = {"agreement": agreement(x), "gaps": gaps(x), "question_types": question_types(x),
           "popularity": popularity(x), "humans": humans(d)}
    for k, v in out.items():
        v.to_csv(RESULTS / f"E37_judges_{k}.csv", index=False)
    pd.set_option("display.width", 250)
    a = out["agreement"]
    print(a[a.by.isin(["all", "region", "model"])].round(3).to_string(index=False))
    g = out["gaps"]
    print(g[~g.kind.str.startswith("cat:")].pivot_table(index=["model", "reference"], columns=["kind", "judge"], values="gap").round(1).to_string())
    cg = g[g.kind.str.startswith("cat:")].pivot_table(index=["model", "reference", "kind"], columns="judge", values="gap")
    print("category-gap correlation between judges:", round(np.corrcoef(cg.iloc[:, 0], cg.iloc[:, 1])[0, 1], 3))
    print(out["humans"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
