"""Re-judge the full benchmark with the open-weight Llama-3.3-70B-Instruct (OpenRouter, temperature 0).

Same judge prompt as the paper (Appendix prompts). Each of the 812,813 answers (4 models x 203,204 questions)
is scored once. Resumable: results are appended to src/cache/openrouter/llama_full.jsonl and finished ids are
skipped on restart. Jobs are processed in chunks so memory stays small.

Output: src/results/E36_llama_full_scores.csv.gz (model, region, entity_id, pregunta, score_llama)
Usage:  nohup python src/llama_full_judge.py --workers 32 > src/logs/llama_full.log 2>&1 &
"""
import argparse
import hashlib
import json
import os

import pandas as pd

from common import CACHE, RESULTS, complete_models, load
from openai_eval import JUDGE_PROMPT, parse_score, run

URL = "https://openrouter.ai/api/v1/chat/completions"
JUDGE = "meta-llama/llama-3.3-70b-instruct"
PATH = CACHE / "openrouter" / "llama_full.jsonl"


def jid(r):
    return hashlib.md5(f"{r.model}|{r.region}|{r.entity_id}|{r.pregunta}".encode()).hexdigest()


def done_ids():
    if not PATH.exists():
        return set()
    with open(PATH) as f:
        return {json.loads(line)["id"] for line in f if line.strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=20000)
    ap.add_argument("--limit", type=int, default=None, help="only the first N answers (throughput test)")
    args = ap.parse_args()
    PATH.parent.mkdir(parents=True, exist_ok=True)
    models, _ = complete_models(verbose=False)
    d = load(models)[["model", "region", "entity_id", "pregunta", "respuesta", "respuesta_gpt5"]]
    d = d.sample(frac=1, random_state=13).reset_index(drop=True)  # mixed order: partial results stay balanced
    if args.limit:
        d = d.head(args.limit)
    d["id"] = [jid(r) for r in d.itertuples()]
    done = done_ids()
    todo = d[~d.id.isin(done)]
    print(f"answers {len(d):,} | done {len(d) - len(todo):,} | to run {len(todo):,}", flush=True)
    key = os.environ["OPENROUTER_API_KEY"]
    params = {"temperature": 0, "provider": {"sort": "price"}}
    for start in range(0, len(todo), args.chunk):
        part = todo.iloc[start:start + args.chunk]
        run([{"id": r.id, "model": JUDGE, "params": params,
              "prompt": JUDGE_PROMPT.format(question=r.pregunta, reference=r.respuesta, answer=r.respuesta_gpt5)}
             for r in part.itertuples()], PATH, key, args.workers, URL)
        print(f"chunk done: {min(start + args.chunk, len(todo)):,}/{len(todo):,}", flush=True)
    with open(PATH) as f:
        res = pd.DataFrame([json.loads(line) for line in f if line.strip()])
    res["score_llama"] = res.text.map(parse_score)
    out = d.merge(res[["id", "score_llama"]], on="id", how="left")
    out[["model", "region", "entity_id", "pregunta", "score_llama"]].to_csv(RESULTS / "E36_llama_full_scores.csv.gz", index=False, compression="gzip")
    print("scored:", int(out.score_llama.notna().sum()), "of", len(out), flush=True)


if __name__ == "__main__":
    main()
