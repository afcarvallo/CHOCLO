"""Compare entity representations: OpenAI text-embedding-3-large vs. the hidden states of Gemma-3-4B and
Qwen2.5-7B (middle layer, mean pooling, contextual prompt) on the same stratified sample of 12,600 entities.

Figure: one row per representation, UMAP colored by category (left) and by residual LLM-judge score
(right; mean over the four models minus the category x region mean). Also linear CKA between spaces.
Outputs: paper/figures/embedding_compare.pdf, src/results/E42_embedding_cka.csv
Usage:   python src/figure_embedding_compare.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from common import CACHE, FIGURES, RESULTS, ROOT
from experiments import CATEGORY_ORDER
from probe import targets

SEED = 13
CAT_COLOR = dict(zip(CATEGORY_ORDER, ["#4a3aa7", "#2a78d6", "#eb6834", "#d4a017", "#1baf7a", "#8c8c86", "#c2185b"]))


def linear_cka(X, Y):
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    hsic = np.linalg.norm(X.T @ Y, "fro") ** 2
    return hsic / (np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro"))


def main():
    import umap
    smp = ROOT / "gpu_probe" / "sample"
    meta = pd.read_csv(ROOT / "gpu_probe" / "bundle" / "entities.csv")
    z = np.load(smp / "gemma_contextual.npz")
    idx = z["index"]
    m = meta.iloc[idx].reset_index(drop=True)
    m["group"] = m.region + "|" + m.categoria
    T = targets().reindex(m.entity_id)
    m["score"] = T.mean(axis=1).to_numpy()
    m["resid"] = m.score - m.groupby("group").score.transform("mean")
    openai = np.load(CACHE / "embeddings" / "contextual.npy", mmap_mode="r")
    reps = {"OpenAI text-embedding-3-large": np.asarray(openai[idx], dtype=np.float32),
            "Gemma-3-4B (layer 17/34)": z["x"].astype(np.float32),
            "Qwen2.5-7B (layer 14/28)": np.load(smp / "qwen_contextual.npz")["x"].astype(np.float32)}
    pcs = {k: PCA(50, random_state=SEED).fit_transform((v - v.mean(0)) / (v.std(0) + 1e-6)) for k, v in reps.items()}
    names = list(reps)
    cka = pd.DataFrame([[linear_cka(pcs[a], pcs[b]) for b in names] for a in names], index=names, columns=names)
    cka.to_csv(RESULTS / "E42_embedding_cka.csv")
    print(cka.round(3).to_string(), flush=True)
    order = np.random.default_rng(SEED).permutation(len(m))
    lim = np.nanpercentile(np.abs(m.resid), 95)
    fig, ax = plt.subplots(3, 2, figsize=(7.2, 9.6))
    for i, k in enumerate(names):
        Z = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=SEED).fit_transform(pcs[k])[order]
        mm = m.iloc[order].reset_index(drop=True)
        for c in CATEGORY_ORDER:
            sel = (mm.categoria == c).to_numpy()
            ax[i, 0].scatter(Z[sel, 0], Z[sel, 1], s=1.5, color=CAT_COLOR[c], alpha=0.6, label=c.replace("_", " "), rasterized=True)
        sc = ax[i, 1].scatter(Z[:, 0], Z[:, 1], s=1.5, c=mm.resid, cmap="RdBu", vmin=-lim, vmax=lim, alpha=0.8, rasterized=True)
        ax[i, 0].set_ylabel(k, fontsize=9)
        for a in ax[i]:
            a.set_xticks([]), a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
        print("umap", k, flush=True)
    ax[0, 0].set_title("category", fontsize=10)
    ax[0, 1].set_title("residual LLM-judge score", fontsize=10)
    ax[0, 0].legend(markerscale=5, fontsize=7, frameon=False, loc="best")
    cb = fig.colorbar(sc, ax=ax[:, 1], fraction=0.03, pad=0.02)
    cb.set_label("score − category×region mean", fontsize=8)
    fig.savefig(FIGURES / "embedding_compare.pdf", bbox_inches="tight", dpi=300)


if __name__ == "__main__":
    main()
