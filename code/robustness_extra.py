"""Robustness checks that reuse existing scores. No model API calls.

Writes src/results/E30_*.csv and prints a short summary.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import CACHE, REGIONS, RESULTS, ROOT, _read, inventory, normalize_country
from human_judge_agreement import load as load_human

MODELS = {
    "Deepseek_v31": "DeepSeek-V3.1",
    "GPT4o_mini": "GPT-4o-mini",
    "Gemma_4b": "Gemma-3-4B",
    "qwen25_7b": "Qwen2.5-7B",
}
ORDER = list(MODELS.values())
CATS = ["dish", "fauna", "flora", "geography", "object", "public_figure", "tradition"]
COUNTRY_EN = {
    "México": "Mexico", "Perú": "Peru", "Panamá": "Panama", "República Dominicana": "Dominican Republic",
    "Alemania": "Germany", "Bélgica": "Belgium", "Croacia": "Croatia", "Dinamarca": "Denmark",
    "Eslovaquia": "Slovakia", "España": "Spain", "Finlandia": "Finland", "Francia": "France", "Grecia": "Greece",
    "Hungría": "Hungary", "Irlanda": "Ireland", "Islandia": "Iceland", "Italia": "Italy", "Noruega": "Norway",
    "Polonia": "Poland", "Reino Unido": "United Kingdom", "República Checa": "Czech Republic", "Rumania": "Romania",
    "Rusia": "Russia", "Suecia": "Sweden", "Suiza": "Switzerland", "Ucrania": "Ukraine",
}
B = 1000
RNG = np.random.default_rng(13)


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def load_scores():
    """Benchmark answers with the main judge (common.load: Llama-3.3-70B; stored GPT-5-mini in score_gpt_stored)."""
    from common import load
    keys = list(MODELS)
    d = load(keys)
    return d


def question_mean(g):
    return g.score_gpt.mean()


def country_question_means(g):
    return g.groupby("pais").score_gpt.mean()


def balanced_mean(g):
    return country_question_means(g).mean()


def boot_gap(ent, latam_mask_fn, ref_region, balanced=False):
    """Entity bootstrap of a LATAM-minus-ref gap. ent has entity_id, region, pais, n, s (sum of scores)."""
    lat = ent[ent.region == "LATAM"]
    ref = ent[ent.region == ref_region]
    def stat(idx_l, idx_r):
        L, R = lat.iloc[idx_l], ref.iloc[idx_r]
        if balanced:
            mu_l = (L.groupby("pais").s.sum() / L.groupby("pais").n.sum()).mean()
        else:
            mu_l = L.s.sum() / L.n.sum()
        mu_r = R.s.sum() / R.n.sum()
        return 100 * (mu_l - mu_r)
    base_l = np.arange(len(lat))
    base_r = np.arange(len(ref))
    point = stat(base_l, base_r)
    draws = np.empty(B)
    for i in range(B):
        draws[i] = stat(RNG.choice(base_l, len(base_l), replace=True), RNG.choice(base_r, len(base_r), replace=True))
    lo, hi = np.quantile(draws, [0.025, 0.975])
    p = 2 * min((draws <= 0).mean(), (draws >= 0).mean())
    return point, lo, hi, min(p, 1.0)


def main():
    d = load_scores()
    print("rows", len(d), "models", d.model.nunique(), flush=True)

    # Relative and logit gaps from question-level means.
    rel_rows = []
    for model, g in d.groupby("model"):
        mu = g.groupby("region")[["score_gpt", "score_lexico"]].mean()
        for ref in ["Europe", "USA"]:
            rel_rows.append(dict(
                model=model, comparison=f"LATAM-{ref}",
                latam=100 * mu.loc["LATAM", "score_gpt"], ref=100 * mu.loc[ref, "score_gpt"],
                points=100 * (mu.loc["LATAM", "score_gpt"] - mu.loc[ref, "score_gpt"]),
                ratio=mu.loc["LATAM", "score_gpt"] / mu.loc[ref, "score_gpt"],
                rel_pct=100 * (mu.loc["LATAM", "score_gpt"] - mu.loc[ref, "score_gpt"]) / mu.loc[ref, "score_gpt"],
                logit=logit(mu.loc["LATAM", "score_gpt"]) - logit(mu.loc[ref, "score_gpt"]),
                lex_points=100 * (mu.loc["LATAM", "score_lexico"] - mu.loc[ref, "score_lexico"]),
                lex_ratio=mu.loc["LATAM", "score_lexico"] / mu.loc[ref, "score_lexico"],
            ))
    rel = pd.DataFrame(rel_rows)
    rel.to_csv(RESULTS / "E30_relative_gaps.csv", index=False)
    print("\nRELATIVE", flush=True)
    print(rel.round(3).to_string(index=False), flush=True)

    # Entity aggregates for bootstrap.
    ent = d.groupby(["model", "region", "pais", "entity_id"], as_index=False).agg(n=("score_gpt", "size"), s=("score_gpt", "sum"))

    rob_rows = []
    for model in ORDER:
        e = ent[ent.model == model]
        for ref in ["Europe", "USA"]:
            for kind, balanced, mask in [
                ("question", False, None),
                ("equal_country", True, None),
                ("no_chile", False, "no_chile"),
            ]:
                lat = e[e.region == "LATAM"] if kind != "no_chile" else e[(e.region == "LATAM") & (e.pais != "Chile")]
                # rebuild a frame the bootstrap can slice: stack latam (possibly filtered) and ref
                use = pd.concat([lat, e[e.region == ref]], ignore_index=True)
                # inline bootstrap on this slice
                point, lo, hi, p = boot_gap(use, None, ref, balanced=(kind == "equal_country"))
                rob_rows.append(dict(model=model, comparison=f"LATAM-{ref}", kind=kind,
                                     gap=point, lo=lo, hi=hi, p=p))
    rob = pd.DataFrame(rob_rows)
    rob.to_csv(RESULTS / "E30_country_robust_gaps.csv", index=False)
    print("\nROBUST", flush=True)
    print(rob.round(2).to_string(index=False), flush=True)

    # Country x category entity counts, LATAM.
    lat = d[(d.model == "DeepSeek-V3.1") & (d.region == "LATAM")]
    ents = lat.drop_duplicates("entity_id")
    ct = pd.crosstab(ents.pais.map(lambda x: COUNTRY_EN.get(x, x)), ents.categoria)
    ct = ct.reindex(columns=CATS).fillna(0).astype(int)
    ct["total"] = ct.sum(axis=1)
    ct = ct.sort_values("total", ascending=False)
    ct.to_csv(RESULTS / "E30_country_category_counts.csv")
    print("\nCOUNTRY x CATEGORY", flush=True)
    print(ct.to_string(), flush=True)

    # Spain vs rest of Europe, entity means, with sitelink control.
    eu = d[d.region == "Europe"].groupby(["model", "entity_id", "pais", "categoria"], as_index=False).score_gpt.mean()
    cov = pd.read_csv(RESULTS / "E25_coverage_entities.csv")
    cov = cov[cov.region == "Europe"][["entity_id", "sitelinks"]]
    eu = eu.merge(cov, on="entity_id", how="left")
    eu["spain"] = eu.pais.isin(["España", "Spain"]).astype(int)
    spain_rows = []
    for model, g in eu.groupby("model"):
        g = g.dropna(subset=["sitelinks"])
        is_spain = g.spain == 1
        raw = g.loc[is_spain, "score_gpt"].mean() - g.loc[~is_spain, "score_gpt"].mean()
        # residualize on category and log sitelinks via a simple regression
        import statsmodels.formula.api as smf
        m = smf.ols("score_gpt ~ spain + C(categoria) + np.log1p(sitelinks)", data=g).fit(cov_type="HC1")
        spain_rows.append(dict(model=model, n_spain=int(g.spain.sum()), n_rest=int((g.spain == 0).sum()),
                               raw_points=100 * raw, adjusted_points=100 * m.params["spain"],
                               adjusted_p=m.pvalues["spain"],
                               median_sitelinks_spain=g.loc[is_spain, "sitelinks"].median(),
                               median_sitelinks_rest=g.loc[~is_spain, "sitelinks"].median()))
    spain = pd.DataFrame(spain_rows)
    spain.to_csv(RESULTS / "E30_spain.csv", index=False)
    print("\nSPAIN", flush=True)
    print(spain.round(3).to_string(index=False), flush=True)

    # Leave-one-out human vs judge.
    a, _ = load_human()
    wide = a.pivot_table(index="item_id", columns="annotator", values="score")
    key = a.drop_duplicates("item_id").set_index("item_id")["score_gpt"]
    cols = list(wide.columns)
    loo_h, loo_j, single_j = [], [], []
    for held in cols:
        others = [c for c in cols if c != held]
        both = wide[[held] + others].dropna()
        human_ref = both[others].mean(axis=1)
        loo_h.append(stats.spearmanr(both[held], human_ref)[0])
        loo_j.append(stats.spearmanr(key.loc[both.index], human_ref)[0])
        single_j.append(stats.spearmanr(key.loc[both.index], both[held])[0])
    # also judge vs mean of all three, for the same items
    full = wide.dropna()
    rho_mean3 = stats.spearmanr(key.loc[full.index], full.mean(axis=1))[0]
    loo = dict(rho_heldout_vs_mean_of_other_two=float(np.mean(loo_h)),
               rho_judge_vs_mean_of_other_two=float(np.mean(loo_j)),
               rho_judge_vs_single=float(np.mean(single_j)),
               rho_judge_vs_mean_of_three=float(rho_mean3),
               n_annotators=len(cols), n_items=int(full.shape[0]))
    pd.Series(loo).to_csv(RESULTS / "E30_loo_human_judge.csv")
    print("\nLOO", loo, flush=True)

    # Relevance: human-representative subset gaps + name-embedding AUC.
    items = pd.DataFrame(json.loads((ROOT / "annotation_app" / "annotations_relevance" / "items.json").read_text()))
    labels = pd.read_csv(RESULTS / "E19_relevance_items.csv")
    lab = items.merge(labels[["item_id", "majority_representative"]], on="item_id")
    ents_emb = pd.read_csv(CACHE / "embeddings" / "entities.csv").reset_index().rename(columns={"index": "row"})
    j = lab.merge(ents_emb, left_on=["region", "category", "entity"], right_on=["region", "categoria", "entidad"], how="left")
    print("\nRELEVANCE matched", int(j.row.notna().sum()), "of", len(j), flush=True)
    j = j.dropna(subset=["row"]).drop_duplicates("item_id")
    y = j.majority_representative.astype(bool).to_numpy()
    X = np.load(CACHE / "embeddings" / "name.npy", mmap_mode="r")[j.row.astype(int).to_numpy()]
    # PCA-32 inside each fold would be slow; use a fixed random projection for speed.
    proj = RNG.normal(size=(X.shape[1], 32))
    proj /= np.linalg.norm(proj, axis=0, keepdims=True)
    Z = np.asarray(X) @ proj
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=13)
    aucs = []
    for tr, te in skf.split(Z, y):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=400))
        clf.fit(Z[tr], y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(Z[te])[:, 1]))
    # category baseline
    cat_aucs = []
    cat_code = pd.get_dummies(j.category)
    for tr, te in skf.split(cat_code, y):
        clf = LogisticRegression(max_iter=400)
        clf.fit(cat_code.iloc[tr], y[tr])
        cat_aucs.append(roc_auc_score(y[te], clf.predict_proba(cat_code.iloc[te])[:, 1]))
    print(f"name AUC {np.mean(aucs):.3f} category AUC {np.mean(cat_aucs):.3f} base {y.mean():.3f}", flush=True)

    rep = lab[lab.majority_representative]
    # questions of audited representative entities
    keys = rep.assign(entity_id=rep.region + "|" + rep.category + "|" + rep.entity)[["entity_id", "region"]]
    sub = d.merge(keys.drop_duplicates(), on=["entity_id", "region"], how="inner")
    rep_rows = []
    sub_ent = sub.groupby(["model", "region", "entity_id"], as_index=False).agg(n=("score_gpt", "size"), s=("score_gpt", "sum"))
    for model in ORDER:
        e = sub_ent[sub_ent.model == model]
        for ref in ["Europe", "USA"]:
            point, lo, hi, p = boot_gap(e, None, ref, balanced=False)
            rep_rows.append(dict(model=model, comparison=f"LATAM-{ref}", gap=point, lo=lo, hi=hi, p=p,
                                 n_latam=int((e.region == "LATAM").sum()), n_ref=int((e.region == ref).sum())))
    repg = pd.DataFrame(rep_rows)
    repg.to_csv(RESULTS / "E30_representative_gaps.csv", index=False)
    pd.Series(dict(name_auc=float(np.mean(aucs)), category_auc=float(np.mean(cat_aucs)),
                   n_matched=int(len(j)), n_positive=int(y.sum()))).to_csv(RESULTS / "E30_relevance_auc.csv")
    print("\nREP GAPS", flush=True)
    print(repg.round(2).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
