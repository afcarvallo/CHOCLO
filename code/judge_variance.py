"""Two fresh GPT-5-mini judgments of the same 60 answers.

Five answers per model and region, one per entity. The judge is called twice
with the paper prompt and reasoning_effort=minimal, and nothing is written
into the main judge cache.

Usage: python src/judge_variance.py
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

from common import CACHE, REGIONS, RESULTS, _read, inventory
from openai_eval import JUDGE_MODEL, JUDGE_PROMPT, parse_score, run

MODELS = {
    "Deepseek_v31": "DeepSeek-V3.1",
    "GPT4o_mini": "GPT-4o-mini",
    "Gemma_4b": "Gemma-3-4B",
    "qwen25_7b": "Qwen2.5-7B",
}
PER_CELL = 5
SEED = 13


def sample():
    inv = inventory()
    rng = np.random.default_rng(SEED)
    parts = []
    for key, name in MODELS.items():
        for region, path in inv[key].items():
            d = _read(path)
            d = d.drop_duplicates("entidad")
            idx = rng.choice(d.index.to_numpy(), size=min(PER_CELL, len(d)), replace=False)
            part = d.loc[idx, ["entidad", "categoria", "pregunta", "respuesta", "respuesta_gpt5", "score_gpt"]].copy()
            part["model"] = name
            part["region"] = REGIONS[region]
            parts.append(part)
    s = pd.concat(parts, ignore_index=True)
    s.insert(0, "qid", [f"v{i:02d}" for i in range(len(s))])
    return s


def main():
    s = sample()
    path = CACHE / "openai" / "judge_variance_gpt-5-mini.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    jobs = []
    for r in s.itertuples():
        prompt = JUDGE_PROMPT.format(question=r.pregunta, reference=r.respuesta, answer=r.respuesta_gpt5)
        for run_id in ("a", "b"):
            jobs.append({"id": f"{run_id}|{r.qid}", "model": JUDGE_MODEL, "prompt": prompt,
                         "params": {"reasoning_effort": "minimal"}})
    run(jobs, path, os.environ["OPENAI_API_KEY"], workers=8)
    got = {}
    for line in path.read_text().splitlines():
        if line.strip():
            rec = __import__("json").loads(line)
            got[rec["id"]] = parse_score(rec.get("text", ""))
    s["run_a"] = s.qid.map(lambda q: got.get(f"a|{q}"))
    s["run_b"] = s.qid.map(lambda q: got.get(f"b|{q}"))
    s = s.dropna(subset=["run_a", "run_b"])
    s.to_csv(RESULTS / "E31_judge_variance.csv", index=False)
    diff = 100 * (s.run_a - s.run_b).abs()
    print("n", len(s), flush=True)
    print("spearman", round(stats.spearmanr(s.run_a, s.run_b).correlation, 3), flush=True)
    print("mae_points", round(diff.mean(), 2), "median", round(diff.median(), 2), flush=True)
    print("vs original mae A", round((100 * (s.run_a - s.score_gpt).abs()).mean(), 2),
          "B", round((100 * (s.run_b - s.score_gpt).abs()).mean(), 2), flush=True)
    print("mean A", round(100 * s.run_a.mean(), 1), "B", round(100 * s.run_b.mean(), 1),
          "original", round(100 * s.score_gpt.mean(), 1), flush=True)


if __name__ == "__main__":
    main()
