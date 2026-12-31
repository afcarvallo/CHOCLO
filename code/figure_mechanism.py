"""Main-text figure: entity-level LLM-judge score by number of Wikipedia language editions, by region.

(a) Mean entity-level score (main judge, averaged over the four models) per edition bin, with 95% CIs;
(b) share of each region's entities in each bin.
Output: paper/figures/mechanism_editions.pdf, src/results/E39_mechanism_editions.csv
Usage:  python src/figure_mechanism.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIGURES, RESULTS, complete_models, entity_scores, load
from experiments import REGION_COLOR, REGION_ORDER

BINS = [0, 1, 2, 4, 8, 16, 32, 1000]
LABELS = ["1", "2", "3–4", "5–8", "9–16", "17–32", "33+"]


def main():
    models, _ = complete_models(verbose=False)
    e = entity_scores(load(models)).groupby(["entity_id", "region"]).score_gpt.mean().mul(100).reset_index()
    cov = pd.read_csv(RESULTS / "E25_coverage_entities.csv")[["entity_id", "sitelinks"]]
    e = e.merge(cov, on="entity_id").dropna(subset=["sitelinks"])
    e["bin"] = pd.cut(e.sitelinks, BINS, labels=LABELS)
    t = e.groupby(["region", "bin"], observed=True).score_gpt.agg(["mean", "sem", "size"]).reset_index()
    t["share"] = t["size"] / t.groupby("region")["size"].transform("sum")
    t.to_csv(RESULTS / "E39_mechanism_editions.csv", index=False)
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.4, 2.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    x = np.arange(len(LABELS))
    for k, r in enumerate(REGION_ORDER):
        g = t[t.region == r].set_index("bin").reindex(LABELS)
        ok = g["size"].fillna(0) >= 30
        a.errorbar(x[ok], g["mean"][ok], yerr=1.96 * g["sem"][ok], color=REGION_COLOR[r], marker="o", ms=3.5,
                   lw=1.5, capsize=0, label=r)
        b.bar(x + (k - 1) * 0.27, 100 * g["share"].fillna(0), width=0.27, color=REGION_COLOR[r])
    a.set_ylabel("Judge score", fontsize=7)
    b.set_ylabel("% entities", fontsize=7)
    b.set_xlabel("Wikipedia language editions with an article", fontsize=8)
    b.set_xticks(x, LABELS, fontsize=7)
    for ax in (a, b):
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    a.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout(h_pad=0.4)
    fig.savefig(FIGURES / "mechanism_editions.pdf", bbox_inches="tight")
    print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
