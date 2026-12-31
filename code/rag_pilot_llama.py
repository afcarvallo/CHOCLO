"""Re-score the Wikipedia-article check (E29) with the main judge, Llama-3.3-70B-Instruct (OpenRouter, temperature 0,
same prompt and settings as llama_full_judge.py). Both answers of each of the 51 questions are scored: the stored
closed-book answer and the answer given with the lead of the Spanish article.
Output: src/results/E29_rag_pilot_llama.csv and the mean score (x100) by region.
Usage:  python src/rag_pilot_llama.py
"""
import json
import os

import pandas as pd

from common import CACHE, RESULTS
from openai_eval import JUDGE_PROMPT, parse_score, run

URL = "https://openrouter.ai/api/v1/chat/completions"
JUDGE = "meta-llama/llama-3.3-70b-instruct"
PATH = CACHE / "openrouter" / "rag_pilot_llama.jsonl"


def main():
    d = pd.read_csv(RESULTS / "E29_rag_pilot.csv")
    params = {"temperature": 0, "provider": {"sort": "price"}}
    jobs = [{"id": f"{r.qid}|{kind}", "model": JUDGE, "params": params,
             "prompt": JUDGE_PROMPT.format(question=r.pregunta, reference=r.respuesta, answer=ans)}
            for r in d.itertuples() for kind, ans in [("closed", r.respuesta_gpt5), ("rag", r.rag_answer)]]
    PATH.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if PATH.exists():
        done = {json.loads(l)["id"] for l in open(PATH) if l.strip()}
    todo = [j for j in jobs if j["id"] not in done]
    if todo:
        run(todo, PATH, os.environ["OPENROUTER_API_KEY"], 8, URL)
    res = {json.loads(l)["id"]: parse_score(json.loads(l)["text"]) for l in open(PATH) if l.strip()}
    d["closed_llama"] = d.qid.map(lambda q: res.get(f"{q}|closed"))
    d["rag_llama"] = d.qid.map(lambda q: res.get(f"{q}|rag"))
    d.to_csv(RESULTS / "E29_rag_pilot_llama.csv", index=False)
    print(d[["closed_llama", "rag_llama"]].notna().sum().to_dict())
    print((100 * d.groupby("region")[["closed_llama", "rag_llama", "closed_judge", "rag_judge"]].mean()).round(1))


if __name__ == "__main__":
    main()
