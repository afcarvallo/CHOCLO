"""Does connectivity in the Wikipedia link graph (PageRank) predict what models know beyond corpus frequency? (E50)

PageRank: danker 2026-12-11 allwiki (union of the links of all Wikipedia editions, by Wikidata item, CC BY-SA 3.0),
restricted to CHOCLO items in results/E50_pagerank_entities.csv. Frequency: infini-gram counts in OLMo-mix (E40).
In-links: es+en Wikipedia (link_counts.py); entities still without counts are left out of the in-link tests.
Partial Spearman correlations are computed within category x region cells, with a bootstrap over Wikidata items; gaps
use the specification of the frequency appendix (category fixed effects, decile indicators, HC1 errors).
Outputs: src/results/E50_*.csv and LaTeX rows/figure in --out
Usage:   python src/pagerank_analysis.py [--out DIR]
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from common import CACHE, RESULTS, complete_models, entity_scores, load

MODELS = ["DeepSeek-V3.1", "GPT-4o-mini", "Gemma-3-4B", "Qwen2.5-7B"]
RAW = {"fq": "count", "pr": "pagerank", "sl": "sitelinks", "pv": "pageviews_60d", "le": "length", "li": "links"}
GREY, FREQ, EDFREQ, INK = "#8a8a85", "#4a3aa7", "#e87ba4", "#3d3d3a"
BARS = ["#dcd8f0", "#b3aadd", "#7f72c4", "#4a3aa7"]


def boot(d, x, z, n=1000, seed=0):
    """Spearman of x with the score within cells, partialling out z; 95% CI from a bootstrap over items."""
    cols = [x, "score_gpt", *z]
    A = d.groupby("cell")[cols].rank()
    A = (A - A.groupby(d["cell"]).transform("mean")).to_numpy(float)
    code, u = pd.factorize(d.qid)

    def est(w):
        X = A - np.average(A, axis=0, weights=w)
        P = np.linalg.inv((X * w[:, None]).T @ X)
        return -P[0, 1] / np.sqrt(P[0, 0] * P[1, 1])

    rng = np.random.default_rng(seed)
    b = [est(np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[code].astype(float)) for _ in range(n)]
    return est(np.ones(len(d))), *np.percentile(b, [2.5, 97.5])


def partials(e, tests, tag):
    rows = []
    for m in MODELS:
        g = e[e.model == m]
        for region, h in [("All", g), *g.groupby("region")]:
            for x, z in tests:
                r, lo, hi = boot(h.reset_index(drop=True), x, z)
                rows.append({"model": m, "region": region, "x": x, "given": "+".join(z), "rho": r, "lo": lo, "hi": hi,
                             "n": len(h)})
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / f"E50_partial_{tag}.csv", index=False)
    return d


SPECS = {"Cat.": [], "+Freq.": ["fq"], "+PR": ["pr"], "+Freq.+PR": ["fq", "pr"], "+Freq.+Ed.": ["fq", "sl"],
         "+Freq.+Ed.+PR": ["fq", "sl", "pr"]}


def gaps(e):
    rows = []
    for m in MODELS:
        g = e[e.model == m].copy()
        for k in ("fq", "pr", "sl"):
            g[k + "_d"] = pd.qcut(g[k].rank(method="first"), 10, labels=False)
        for label, ks in SPECS.items():
            f = smf.ols("I(100*score_gpt) ~ C(region, Treatment('LATAM')) + C(categoria)"
                        + "".join(f" + C({k}_d)" for k in ks), g).fit(cov_type="HC1")
            for ref in ("Europe", "USA"):
                k = f"C(region, Treatment('LATAM'))[T.{ref}]"
                lo, hi = f.conf_int().loc[k]
                rows.append({"model": m, "controls": label, "reference": ref, "gap": -f.params[k], "lo": -hi, "hi": -lo,
                             "p": f.pvalues[k], "adj_r2": f.rsquared_adj, "n": int(f.nobs)})
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "E50_gap.csv", index=False)
    return d


def quartiles(e):
    """Mean score by PageRank quartile inside frequency quartile, both cut within category x region cells."""
    g = e.groupby(["entity_id", "cell"]).agg(score=("score_gpt", "mean"), fq=("fq", "first"), pr=("pr", "first")).reset_index()
    cut = lambda s: pd.qcut(s.rank(method="first"), 4, labels=False) + 1
    g["f"] = g.groupby("cell").fq.transform(cut)
    g["p"] = g.groupby(["cell", "f"]).pr.transform(cut)
    t = g.groupby(["f", "p"]).score.agg(["mean", "sem", "size"]).mul([100, 100, 1]).reset_index()
    t.to_csv(RESULTS / "E50_quartiles.csv", index=False)
    return t


def figure(t, gap, out):
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#b5b4ad", "axes.linewidth": 0.6})
    fig, ax = plt.subplots(1, 3, figsize=(6.8, 2.3), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    for p in range(1, 5):
        h = t[t.p == p]
        ax[0].bar(h.f + (p - 2.5) * 0.2, h["mean"], 0.19, yerr=1.96 * h["sem"], color=BARS[p - 1], ecolor=INK,
                  error_kw={"lw": 0.8}, label=f"Q{p}")
    ax[0].set_xticks(range(1, 5), ["Q1\n(rare)", "Q2", "Q3", "Q4\n(frequent)"])
    ax[0].set_xlabel("Corpus frequency quartile")
    ax[0].set_ylabel("Judge score")
    ax[0].legend(title="PageRank quartile", ncol=4, fontsize=6.5, title_fontsize=7, frameon=False, loc="lower center",
                 bbox_to_anchor=(0.5, 1.0), handlelength=1, columnspacing=0.8)
    y = np.arange(4)[::-1]
    for a, ref in zip(ax[1:], ("Europe", "USA")):
        for c, col, off, face in [("Cat.", GREY, 0.24, "white"), ("+Freq.", FREQ, 0, FREQ), ("+Freq.+PR", EDFREQ, -0.24, EDFREQ)]:
            h = gap[(gap.controls == c) & (gap.reference == ref)].set_index("model").loc[MODELS]
            a.errorbar(h.gap, y + off, xerr=[h.gap - h.lo, h.hi - h.gap], fmt="o", ms=4.5, color=col, mfc=face, lw=0.9,
                       label={"Cat.": "Category only", "+Freq.": "+ Frequency", "+Freq.+PR": "+ Frequency + PageRank"}[c])
        a.axvline(0, color="#b5b4ad", lw=0.8, zorder=0)
        a.set_yticks(y, MODELS if ref == "Europe" else [])
        a.set_xlabel(f"LATAM $-$ {ref} (points)")
    h, lab = ax[1].get_legend_handles_labels()
    fig.legend(h, lab, ncol=3, fontsize=6.5, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.02),
               handletextpad=0.2, columnspacing=0.7)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=7, length=0)
    fig.tight_layout(rect=(0, 0, 1, 0.97), w_pad=0.8)
    fig.savefig(out / "figures" / "pagerank.pdf", bbox_inches="tight")


LABEL = {"fq": "Frequency", "pr": "PageRank", "sl": "Language editions", "li": "In-links", "fq+sl": "Freq., editions",
         "fq+sl+pv+le": "Freq., editions, views, length", "fq+li": "Freq., in-links", "fq+li+sl": "Freq., in-links, editions",
         "fq+pr": "Freq., PageRank", "": "--"}


def rho_rows(d, path):
    d = d[d.region == "All"]
    lines = []
    for (x, z), h in d.groupby(["x", "given"], sort=False):
        h = h.set_index("model").loc[MODELS]
        cells = [f"${r.rho:.2f}$ {{\\scriptsize $[{r.lo:.2f},{r.hi:.2f}]$}}" for r in h.itertuples()]
        lines.append(f"{LABEL[x]} & {LABEL[z]} & " + " & ".join(cells) + r" \\")
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RESULTS.parent)
    out = ap.parse_args().out
    for sub in ("tables", "figures"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(RESULTS / "E40_infinigram_v4_olmo-mix-1124_llama.csv")[["entity_id", "count"]].dropna()
    cov = pd.read_csv(RESULTS / "E25_coverage_entities.csv").drop(columns=["region", "categoria"])
    pr = pd.read_csv(RESULTS / "E50_pagerank_entities.csv")
    names = pd.read_csv(CACHE / "embeddings" / "entities.csv")[["entity_id", "entidad"]]
    names = names[names.entidad.str.replace(r"\(.*?\)", "", regex=True).str.split().str.len() >= 2]
    models, _ = complete_models(verbose=False)
    e = entity_scores(load(models)).merge(c, on="entity_id").merge(cov, on="entity_id").merge(names, on="entity_id")
    e = e.merge(pr, on="qid").dropna(subset=["score_gpt", "count", "sitelinks", "pageviews_60d", "length"])
    e["cell"] = e.region + "|" + e.categoria
    lp = RESULTS / "E50_incoming_links.csv"
    if lp.exists():
        li = pd.read_csv(lp).dropna(subset=["links_es"])
        li = li[~li.in_en | li.links_en.notna()]
        e = e.merge(li.assign(links=li.links_es + li.links_en.fillna(0))[["qid", "links"]], on="qid", how="left")
    else:
        e["links"] = np.nan
    for k, col in RAW.items():
        e[k] = np.log10(e[col] + (0 if k in ("pr", "le") else 1))
    one = e.drop_duplicates("entity_id")
    pd.set_option("display.width", 220)
    print("entities", len(one), "with in-links", one.links.notna().sum())
    print(one.groupby("region")[list(RAW.values())].median().to_string())
    print(one[list(RAW)].corr("spearman").round(2).to_string())
    main_tests = [("fq", []), ("sl", []), ("pr", []), ("pr", ["fq"]), ("pr", ["fq", "sl"]), ("pr", ["fq", "sl", "pv", "le"])]
    d = partials(e, main_tests, "main")
    rho_rows(d, out / "tables" / "pagerank_partial.tex")
    d["s"] = [f"{r.rho:.3f} [{r.lo:.3f},{r.hi:.3f}]" for r in d.itertuples()]
    print(d.pivot(index=["x", "given", "region"], columns="model", values="s").to_string())
    if one.links.notna().any():
        tests = [("li", []), ("pr", ["fq"]), ("pr", ["fq", "li"]), ("pr", ["fq", "li", "sl"]), ("li", ["fq", "pr"])]
        f = partials(e.dropna(subset=["links"]), tests, "links")
        rho_rows(f, out / "tables" / "pagerank_links.tex")
        f["s"] = [f"{r.rho:.3f} [{r.lo:.3f},{r.hi:.3f}]" for r in f.itertuples()]
        print(f.pivot(index=["x", "given", "region"], columns="model", values="s").to_string())
    g = gaps(e)
    g["s"] = [f"${r.gap:+.1f}{'^{*}' if r.p < 0.05 else ''}$" for r in g.itertuples()]
    p = g.pivot(index="model", columns=["reference", "controls"], values="s").loc[MODELS]
    lines = [m + " & " + " & ".join(p.loc[m, (r, s)] for r in ("Europe", "USA") for s in SPECS) + r" \\" for m in MODELS]
    (out / "tables" / "pagerank_gap.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(g[g.reference == "USA"].pivot(index="controls", columns="model", values="adj_r2").loc[list(SPECS)].round(3).to_string())
    t = quartiles(e)
    print(t.pivot(index="f", columns="p", values="mean").round(1).to_string())
    figure(t, g, out)


if __name__ == "__main__":
    main()
