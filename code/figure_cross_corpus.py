"""Main-text figure: LATAM gap with and without pre-training frequency controls, from three public corpora.

Dot plot from E44_cross_gap.csv (multi-word names, cross-corpus subsample): for each model and reference region,
the gap with category fixed effects only, adding frequency deciles from each corpus, and adding language editions.
Output: paper/figures/cross_corpus_gap.pdf
Usage:  python src/figure_cross_corpus.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from common import FIGURES, RESULTS

MODELS = ["DeepSeek-V3.1", "GPT-4o-mini", "Gemma-3-4B", "Qwen2.5-7B"]
CORPORA = [("OLMo-mix-1124", "o"), ("Dolma v1.7", "s"), ("RedPajama", "^")]
GREY, FREQ, EDFREQ, INK = "#8a8a85", "#4a3aa7", "#e87ba4", "#3d3d3a"


def main():
    g = pd.read_csv(RESULTS / "E44_cross_gap.csv")
    g = g[g.names == "multiword"]
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#b5b4ad", "axes.linewidth": 0.6})
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.05), sharey=True)
    y = np.arange(len(MODELS))[::-1]
    for ax, ref in zip(axes, ["Europe", "USA"]):
        h = g[g.reference == ref]
        get = lambda m, c: h[(h.model == m) & (h.controls == c)].gap.iloc[0]
        for yi, m in zip(y, MODELS):
            base = get(m, "category")
            ax.plot([base], [yi], "o", ms=6, mfc="white", mec=GREY, mew=1.3, zorder=3)
            for k, (corp, mk) in enumerate(CORPORA):
                off = (k - 1) * 0.2
                ax.plot([get(m, f"+ frequency ({corp})")], [yi + off], mk, ms=5, color=FREQ, mec="white", mew=0.5, zorder=4)
                ax.plot([get(m, f"+ editions + frequency ({corp})")], [yi + off], mk, ms=5, color=EDFREQ, mec="white", mew=0.5, zorder=4)
        ax.axvline(0, color="#b5b4ad", lw=0.8, zorder=1)
        ax.set_title(f"LATAM vs. {ref}", fontsize=8, color=INK)
        ax.grid(axis="x", color="#e6e5df", lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=INK)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(MODELS)
    handles = [Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=GREY, mew=1.2, label="Category only"),
               Line2D([], [], ls="", marker="o", ms=5, color=FREQ, label="+ Frequency"),
               Line2D([], [], ls="", marker="o", ms=5, color=EDFREQ, label="+ Editions + frequency")]
    handles += [Line2D([], [], ls="", marker=mk, ms=4, color=INK, label={"OLMo-mix-1124": "OLMo", "Dolma v1.7": "Dolma", "RedPajama": "RedPajama"}[c]) for c, mk in CORPORA]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.55, 1.13),
               handletextpad=0.2, columnspacing=0.8)
    fig.supxlabel("LATAM $-$ reference (judge points); negative = LATAM lower", fontsize=7.5, color=INK, y=0.07)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(FIGURES / "cross_corpus_gap.pdf", bbox_inches="tight")
    fig.savefig(FIGURES.parent.parent / "src" / "logs" / "cross_corpus_gap_preview.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
