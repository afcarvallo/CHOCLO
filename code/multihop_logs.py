"""Multi-hop analysis from the generation logs (E17): judge scores by the number of triplets recorded as grounding
each question (column tripletas_usadas, available for 46% of the questions), plus difficulty statistics.
Outputs: src/results/E17_multihop.csv, E17_triplets_by_difficulty.csv, E17_length_by_difficulty.csv,
         E17_zero_by_difficulty.csv
Usage:   python src/multihop_logs.py
"""
import pandas as pd

from common import DATA, RESULTS, complete_models, load


def main():
    models, _ = complete_models(verbose=False)
    d = load(models)
    tr = []
    for r, reg in [("latam", "LATAM"), ("europa", "Europe"), ("eeuu", "USA")]:
        t = pd.read_excel(DATA / f"Score_GPT4o_mini_{r}.xlsx", usecols=["entidad", "pregunta", "tripletas_usadas"])
        t["region"] = reg
        tr.append(t)
    tr = pd.concat(tr).drop_duplicates(["region", "entidad", "pregunta"])
    tr["n_trip"] = pd.to_numeric(tr.tripletas_usadas, errors="coerce")
    d = d.merge(tr[["region", "entidad", "pregunta", "n_trip"]], on=["region", "entidad", "pregunta"], how="left")
    z = d.assign(zero=d.score_gpt == 0).groupby("dificultad").zero.mean()
    z.to_csv(RESULTS / "E17_zero_by_difficulty.csv")
    x = d[d.n_trip.notna()].copy()
    x["trip_bin"] = pd.cut(x.n_trip, [0, 1, 2, 4, 7, 100], labels=["1", "2", "3-4", "5-7", "8+"])
    t = x.groupby(["trip_bin", "model"], observed=True).score_gpt.mean().unstack().mul(100)
    g = x.groupby(["trip_bin", "region"], observed=True).score_gpt.mean().unstack().mul(100)
    g["LATAM-Europe"], g["LATAM-USA"] = g.LATAM - g.Europe, g.LATAM - g.USA
    n = x[x.model == "GPT-4o-mini"].groupby("trip_bin", observed=True).size().rename("questions")
    out = pd.concat([n, t, g[["LATAM-Europe", "LATAM-USA"]]], axis=1).round(1)
    out.to_csv(RESULTS / "E17_multihop.csv")
    x[x.model == "GPT-4o-mini"].groupby("dificultad").n_trip.agg(["mean", "median"]).round(2).to_csv(RESULTS / "E17_triplets_by_difficulty.csv")
    y = d[d.model == "GPT-4o-mini"]
    y.assign(ref=y.respuesta.str.split().str.len(), q=y.pregunta.str.split().str.len()).groupby("dificultad")[["q", "ref"]].mean().round(1).to_csv(RESULTS / "E17_length_by_difficulty.csv")
    print(out.to_string()); print(z.round(3))


if __name__ == "__main__":
    main()
