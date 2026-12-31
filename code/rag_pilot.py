"""Pilot: GPT-4o-mini answers 54 questions with the Spanish Wikipedia article in the prompt.

Eighteen questions per region, one per entity, stratified by category, restricted to
entities with an exact Spanish Wikipedia title. The same GPT-5-mini judge scores the
stored closed-book answer and the with-article answer.

Usage: python src/rag_pilot.py
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from common import CACHE, REGIONS, RESULTS, _read, inventory
from openai_eval import JUDGE_PROMPT, call, parse_score

SEED = 13
PER_REGION = 18
EXCHARS = 8000
API = "https://es.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "CHOCLO-benchmark-research/1.0 (https://github.com/afcarvallo/CHOCLO)"}
OUT = CACHE / "rag_pilot"
ANSWER_MODEL = "gpt-4o-mini"
JUDGE_MODEL = "gpt-5-mini"

RAG_PROMPT = (
    "Responde la siguiente pregunta de forma breve y precisa, en español, "
    "usando el artículo de Wikipedia que aparece a continuación.\n"
    "Artículo:\n{article}\n"
    "Pregunta: {question}"
)


def sample():
    inv = inventory()
    frames = []
    for region, path in inv["GPT4o_mini"].items():
        d = _read(path)
        d["region"] = REGIONS[region]
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["entity_id"] = d.region + "|" + d.categoria + "|" + d.entidad
    pv = pd.read_csv(RESULTS / "E13_pageviews.csv")
    pv = pv[pv.match == "exact"][["entity_id", "wiki_title"]]
    d = d.merge(pv, on="entity_id", how="inner")
    d = d.drop_duplicates("entity_id")
    rng = np.random.default_rng(SEED)
    parts = []
    for region, g in d.groupby("region"):
        cats = sorted(g.categoria.unique())
        base, extra = divmod(PER_REGION, len(cats))
        chosen = []
        for i, cat in enumerate(cats):
            n = base + (1 if i < extra else 0)
            pool = g[g.categoria == cat]
            idx = rng.choice(pool.index.to_numpy(), size=min(n, len(pool)), replace=False)
            chosen.extend(idx.tolist())
        part = g.loc[chosen]
        if len(part) < PER_REGION:
            rest = g.drop(index=part.index)
            need = PER_REGION - len(part)
            extra_idx = rng.choice(rest.index.to_numpy(), size=min(need, len(rest)), replace=False)
            part = pd.concat([part, g.loc[extra_idx]])
        parts.append(part)
    s = pd.concat(parts, ignore_index=True)
    s.insert(0, "qid", [f"r{i:02d}" for i in range(len(s))])
    return s


def fetch_extracts(titles):
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "extracts.json"
    got = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [t for t in dict.fromkeys(titles) if len(got.get(t) or "") < 200]
    for title in todo:
        for attempt in range(6):
            r = requests.get(API, headers=HEADERS, timeout=60, params={
                "action": "query", "prop": "extracts", "explaintext": 1, "exchars": EXCHARS,
                "exlimit": 1, "redirects": 1, "titles": title, "format": "json", "formatversion": 2,
            })
            if r.status_code == 200:
                break
            time.sleep(2 ** attempt)
        else:
            raise RuntimeError(f"wikipedia {r.status_code}")
        q = r.json().get("query", {})
        page = (q.get("pages") or [{}])[0]
        got[title] = page.get("extract") or ""
        cache.write_text(json.dumps(got, ensure_ascii=False))
        time.sleep(0.05)
    return got


def cached_call(path, jobs, model_params):
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["id"]] = rec
    key = __import__("os").environ["OPENAI_API_KEY"]
    with path.open("a") as out:
        for j in jobs:
            if j["id"] in done and done[j["id"]].get("text"):
                continue
            text, usage = call(j["model"], j["prompt"], key, **model_params)
            rec = {"id": j["id"], "text": text, "usage": usage}
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            done[j["id"]] = rec
            print(j["id"], flush=True)
    return done


def main():
    s = sample()
    extracts = fetch_extracts(s.wiki_title.tolist())
    s["article"] = s.wiki_title.map(extracts).fillna("")
    s["article_chars"] = s.article.str.len()
    print(s.groupby("region").size().to_dict(), "empty", int((s.article_chars < 200).sum()), flush=True)
    s = s[s.article_chars >= 200].copy()
    jobs = [{"id": r.qid, "model": ANSWER_MODEL,
             "prompt": RAG_PROMPT.format(article=r.article[:EXCHARS], question=r.pregunta)}
            for r in s.itertuples()]
    answers = cached_call(OUT / "answers.jsonl", jobs, {"temperature": 0})
    s["rag_answer"] = s.qid.map(lambda q: answers.get(q, {}).get("text"))
    judge_jobs = []
    for r in s.itertuples():
        for kind, ans in (("closed", r.respuesta_gpt5), ("rag", r.rag_answer)):
            judge_jobs.append({
                "id": f"{kind}|{r.qid}", "model": JUDGE_MODEL,
                "prompt": JUDGE_PROMPT.format(question=r.pregunta, reference=r.respuesta, answer=ans),
            })
    judged = cached_call(OUT / "judge.jsonl", judge_jobs, {"reasoning_effort": "minimal"})
    s["closed_judge"] = s.qid.map(lambda q: parse_score(judged.get(f"closed|{q}", {}).get("text", "")))
    s["rag_judge"] = s.qid.map(lambda q: parse_score(judged.get(f"rag|{q}", {}).get("text", "")))
    keep = ["qid", "region", "categoria", "dificultad", "entidad", "wiki_title", "article_chars",
            "pregunta", "respuesta", "respuesta_gpt5", "rag_answer", "score_gpt", "closed_judge", "rag_judge"]
    s[keep].to_csv(RESULTS / "E29_rag_pilot.csv", index=False)
    print(s.groupby("region")[["closed_judge", "rag_judge"]].mean().mul(100).round(1))


if __name__ == "__main__":
    main()
