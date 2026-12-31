"""Test-retest of the Llama-3.3-70B judge (temperature 0): 200 answers already scored in the full run are
judged again with the same prompt and settings, and the two scores are compared.
Output: src/results/E38_llama_retest.csv
Usage:  python src/llama_retest.py
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

from common import CACHE, RESULTS, complete_models, load
from llama_full_judge import JUDGE, URL, jid
from openai_eval import JUDGE_PROMPT, parse_score, read, run


def main():
    models, _ = complete_models(verbose=False)
    d = load(models)[["model", "region", "entity_id", "pregunta", "respuesta", "respuesta_gpt5"]]
    s = pd.read_csv(RESULTS / "E36_llama_full_scores.csv.gz")
    d = d.merge(s, on=["model", "region", "entity_id", "pregunta"]).sample(200, random_state=7)
    d["id"] = [jid(r) for r in d.itertuples()]
    path = CACHE / "openrouter" / "llama_retest.jsonl"
    run([{"id": r.id, "model": JUDGE, "params": {"temperature": 0, "provider": {"sort": "price"}},
          "prompt": JUDGE_PROMPT.format(question=r.pregunta, reference=r.respuesta, answer=r.respuesta_gpt5)}
         for r in d.itertuples()], path, os.environ["OPENROUTER_API_KEY"], 16, URL)
    j = read(path)
    d = d.merge(j.assign(retest=j.text.map(parse_score))[["id", "retest"]], on="id")
    out = dict(n=len(d), identical=(d.score_llama == d.retest).mean(), within_0_1=(abs(d.score_llama - d.retest) <= 0.1).mean(),
               spearman=stats.spearmanr(d.score_llama, d.retest)[0], pearson=np.corrcoef(d.score_llama, d.retest)[0, 1],
               mean_abs_diff=abs(d.score_llama - d.retest).mean(), mean_first=d.score_llama.mean(), mean_retest=d.retest.mean())
    pd.Series(out).to_csv(RESULTS / "E38_llama_retest.csv")
    print(pd.Series(out).round(3).to_string())


if __name__ == "__main__":
    main()
