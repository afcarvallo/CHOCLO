"""Appendix figures for the embedding predictor (E14) and the hidden-state probes (E24).

  A. UMAP of the contextual text-embedding-3-large entity embeddings (stratified sample),
     colored by category, region, and residual LLM-judge score (score minus category x region mean).
  B. Within-group Spearman of linear probes on Gemma-3-4B / Qwen2.5-7B hidden states by layer depth,
     with the OpenAI-embedding probe as reference.
  C. Out-of-fold predicted vs. observed entity-level scores (ridge on embeddings), by region.

Usage: python src/figures_embeddings.py
"""
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from common import CACHE, FIGURES, RESULTS, ROOT
from experiments import CATEGORY_ORDER, REGION_COLOR, REGION_ORDER
from probe import targets

SEED = 13
EMB = CACHE / "embeddings"
CAT_COLOR = dict(zip(CATEGORY_ORDER, ["#4a3aa7", "#2a78d6", "#eb6834", "#d4a017", "#1baf7a", "#8c8c86", "#c2185b"]))
MODELS = ["DeepSeek-V3.1", "GPT-4o-mini", "Gemma-3-4B", "Qwen2.5-7B"]


def data():
    meta = pd.read_csv(EMB / "entities.csv")
    meta["group"] = meta.region + "|" + meta.categoria
    meta["name_key"] = meta.entidad.map(lambda s: re.sub(r"[^\w]+", " ", str(s).lower()).strip())
    T = targets().reindex(meta.entity_id)[MODELS]
    meta["score"] = T.mean(axis=1).to_numpy()
    meta["resid"] = meta.score - meta.groupby("group").score.transform("mean")
    return meta, T


def fig_umap(meta, F, n_per_cell=720):
    import umap
    idx = (meta.reset_index().groupby("group", group_keys=False)
           .apply(lambda g: g.sample(min(len(g), n_per_cell), random_state=SEED))["index"].to_numpy())
    X = PCA(50, random_state=SEED).fit_transform(F[idx])
    Z = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=SEED).fit_transform(X)
    m = meta.iloc[idx].reset_index(drop=True)
    order = np.random.default_rng(SEED).permutation(len(m))
    Z, m = Z[order], m.iloc[order].reset_index(drop=True)
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.4))
    for c in CATEGORY_ORDER:
        k = m.categoria == c
        ax[0].scatter(Z[k, 0], Z[k, 1], s=2, color=CAT_COLOR[c], alpha=0.6, label=c.replace("_", " "), rasterized=True)
    for r in REGION_ORDER:
        k = m.region == r
        ax[1].scatter(Z[k, 0], Z[k, 1], s=2, color=REGION_COLOR[r], alpha=0.5, label=r, rasterized=True)
    lim = np.nanpercentile(np.abs(m.resid), 95)
    sc = ax[2].scatter(Z[:, 0], Z[:, 1], s=2, c=m.resid, cmap="RdBu", vmin=-lim, vmax=lim, alpha=0.8, rasterized=True)
    cb = fig.colorbar(sc, ax=ax[2], fraction=0.046, pad=0.02)
    cb.set_label("score − category×region mean", fontsize=9)
    titles = ["(a) category", "(b) region", "(c) residual LLM-judge score"]
    for a, t in zip(ax, titles):
        a.set_title(t, fontsize=11)
        a.set_xticks([]), a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
    for a in ax[:2]:
        a.legend(markerscale=5, fontsize=8, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(FIGURES / "embedding_umap.pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)
    return len(m)


def fig_layers():
    ref = pd.read_csv(RESULTS / "E14_probe.csv")
    ref = ref[(ref.region == "All") & (ref.predictor == "ridge (contextual)")].set_index("model").within_group_spearman
    hp = RESULTS
    style = {"contextual": ("#2a78d6", "o", "contextual prompt"), "name": ("#1baf7a", "s", "name-only prompt"),
             "entity": ("#eb6834", "^", "entity tokens (KEEN-style)")}
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for a, (model, tag) in zip(ax, [("Gemma-3-4B", "gemma"), ("Qwen2.5-7B", "qwen")]):
        h = pd.read_csv(hp / f"E24_hidden_probe_{tag}.csv")
        h = h[(h.model == model) & (h.region == "All") & h.predictor.str.match(r"ridge \(\w+, mean, layer")]
        h = h.assign(inp=h.predictor.str.extract(r"ridge \((\w+),")[0],
                     depth=h.predictor.str.extract(r"layer (\d+)/(\d+)").astype(int).pipe(lambda x: 100 * x[0] / x[1]))
        for inp, (col, mk, lab) in style.items():
            g = h[h.inp == inp].sort_values("depth")
            a.plot(g.depth, g.within_group_spearman, color=col, marker=mk, lw=1.6, ms=5, label=lab)
        a.axhline(ref[model], color="#5c5c58", ls="--", lw=1.2, label="OpenAI embedding (ridge)")
        a.set_title(model, fontsize=11)
        a.set_xlabel("relative layer depth (%)")
        a.set_xticks([25, 50, 75, 100])
        a.grid(alpha=0.3)
    ax[0].set_ylabel(r"within-group Spearman $\rho_{wg}$")
    ax[1].legend(fontsize=8, frameon=False, loc="lower center")
    fig.tight_layout()
    fig.savefig(FIGURES / "hidden_probe_layers.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_pred(meta, T, F):
    folds = list(GroupKFold(5).split(meta, groups=meta.name_key))
    rows = []
    for model in MODELS:
        y = T[model].to_numpy()
        pred = np.full(len(y), np.nan)
        ok = ~np.isnan(y)
        for tr, te in folds:
            tr, te = tr[ok[tr]], te[ok[te]]
            pred[te] = np.clip(Ridge(alpha=10.0).fit(F[tr], y[tr]).predict(F[te]), 0, 1)
        rows.append(pd.DataFrame(dict(model=model, region=meta.region, y=y, pred=pred)))
    p = pd.concat(rows).dropna()
    p.to_csv(RESULTS / "E14_probe_oof_predictions.csv", index=False)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6), sharex=True, sharey=True)
    for a, r in zip(ax, REGION_ORDER):
        g = p[p.region == r]
        a.hexbin(g.pred, g.y, gridsize=35, cmap="Greys", mincnt=1, bins="log", extent=(0, 1, 0, 1))
        bins = pd.cut(g.pred, np.linspace(0, 1, 11))
        b = g.groupby(bins, observed=True).agg(x=("pred", "mean"), y=("y", "mean"), n=("y", "size"))
        b = b[b.n >= 30]
        a.plot(b.x, b.y, color=REGION_COLOR[r], marker="o", lw=1.8, ms=4, label="binned mean")
        a.plot([0, 1], [0, 1], color="#5c5c58", ls="--", lw=1)
        r2 = 1 - ((g.y - g.pred) ** 2).sum() / ((g.y - g.y.mean()) ** 2).sum()
        a.set_title(f"{r}  ($R^2$={r2:.2f}, $\\rho$={stats.spearmanr(g.pred, g.y)[0]:.2f})", fontsize=10)
        a.set_xlabel("predicted score")
    ax[0].set_ylabel("observed entity-level score")
    fig.tight_layout()
    fig.savefig(FIGURES / "probe_predicted_observed.pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)


def main():
    meta, T = data()
    F = np.load(EMB / "contextual.npy", mmap_mode="r")
    fig_layers()
    print("B done", flush=True)
    fig_pred(meta, T, np.asarray(F, dtype=np.float32))
    print("C done", flush=True)
    n = fig_umap(meta, F)
    print("A done,", n, "points", flush=True)


if __name__ == "__main__":
    main()
