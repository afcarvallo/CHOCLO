"""Agreement with humans of the current GPT-5-mini judge (re-judging configuration) on the 120 human-rated
answers, compared with the stored full-benchmark scores and the two additional judges.

Output: src/results/E35_current_judge_humans.csv
Usage:  python src/judge_current_humans.py
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

from common import CACHE, RESULTS
from human_judge_agreement import load as load_human
from openai_eval import JUDGE_PROMPT, parse_score, read, run


def main():
    h, _ = load_human()
    items = pd.read_csv(RESULTS / "annotation" / "judge_human_agreement_sample.csv")[["item_id", "pregunta", "respuesta", "model_answer"]]
    hi = h.groupby(["item_id", "region", "score_gpt"], as_index=False).score.mean().merge(items, on="item_id")
    path = CACHE / "openai" / "judge_current_gpt-5-mini_humans.jsonl"
    run([{"id": f"h|{r.item_id}", "model": "gpt-5-mini", "params": {"reasoning_effort": "minimal"},
          "prompt": JUDGE_PROMPT.format(question=r.pregunta, reference=r.respuesta, answer=r.model_answer)}
         for r in hi.itertuples()], path, os.environ["OPENAI_API_KEY"], 8)
    j = read(path)
    j["item_id"] = j.id.str.split("|").str[1].astype(int)
    hi = hi.merge(j.assign(current=j.text.map(parse_score))[["item_id", "current"]], on="item_id")
    # leave-one-out: each annotator vs. mean of the other two, and each judge vs. the same mean
    wide = h.pivot_table(index="item_id", columns="annotator", values="score").reindex(hi.item_id)
    ann = list(wide.columns)
    loo = {k: [] for k in ["human", "stored", "current"]}
    for a in ann:
        rest = wide[[x for x in ann if x != a]].mean(axis=1).to_numpy()
        loo["human"].append(stats.spearmanr(wide[a], rest, nan_policy="omit")[0])
        loo["stored"].append(stats.spearmanr(hi.score_gpt, rest)[0])
        loo["current"].append(stats.spearmanr(hi.current, rest)[0])
    out = dict(n=len(hi), rho_mean3_stored=stats.spearmanr(hi.score, hi.score_gpt)[0],
               rho_mean3_current=stats.spearmanr(hi.score, hi.current)[0],
               loo_human=np.mean(loo["human"]), loo_stored=np.mean(loo["stored"]), loo_current=np.mean(loo["current"]),
               mean_human=hi.score.mean(), mean_stored=hi.score_gpt.mean(), mean_current=hi.current.mean(),
               region_dev_kruskal_p_current=stats.kruskal(*[(g.current - g.score).values for _, g in hi.groupby("region")]).pvalue)
    pd.Series(out).to_csv(RESULTS / "E35_current_judge_humans.csv")
    print(pd.Series(out).round(3).to_string())


if __name__ == "__main__":
    main()
