"""Judge the GPT-5.5 subsample (9,450 questions x 5 models) with the main judge, Llama-3.3-70B (temperature 0).

For the four benchmark models the full-run Llama scores are reused (same answers, same judge); only the GPT-5.5
answers are judged anew. Writes src/results/E12_openai_subsample_scores_llama.csv, with `judge` = Llama score,
`judge_gpt5mini` = the GPT-5-mini re-judging, and `original_judge` = the stored GPT-5-mini score.
Usage: python src/gpt55_llama.py
"""
import os

import pandas as pd

from common import CACHE, RESULTS
from llama_full_judge import JUDGE, URL
from openai_eval import JUDGE_PROMPT, parse_score, read, run


def main():
    s = pd.read_csv(RESULTS / "E12_openai_subsample_scores.csv").rename(columns={"judge": "judge_gpt5mini"})
    full = pd.read_csv(RESULTS / "E36_llama_full_scores.csv.gz")
    s = s.merge(full.rename(columns={"score_llama": "judge"}), on=["model", "region", "entity_id", "pregunta"], how="left")
    new = s[s.judge.isna() & s.answer.notna()]
    path = CACHE / "openrouter" / "llama_gpt55_subsample.jsonl"
    run([{"id": r.jid, "model": JUDGE, "params": {"temperature": 0, "provider": {"sort": "price"}},
          "prompt": JUDGE_PROMPT.format(question=r.pregunta, reference=r.respuesta, answer=r.answer)}
         for r in new.itertuples()], path, os.environ["OPENROUTER_API_KEY"], 32, URL)
    j = read(path)
    sc = dict(zip(j.id, j.text.map(parse_score)))
    s["judge"] = s.judge.fillna(s.jid.map(sc))
    s.to_csv(RESULTS / "E12_openai_subsample_scores_llama.csv", index=False)
    print(s.groupby(["model", "region"]).judge.mean().unstack().mul(100).round(1), "\nmissing:", int(s.judge.isna().sum()))


if __name__ == "__main__":
    main()
