"""Incoming links of the entities with corpus counts, in the Spanish and English Wikipedias (E50).

Counts come from CirrusSearch (prop=cirrusdoc, incoming_links); English titles from the interlanguage links of the
Spanish article. PageRank is computed on all editions, so es+en is a partial in-degree. Entities are queried in
random order, one paced request at a time. Cache: src/cache/links/ (resumable).
Output: src/results/E50_incoming_links.csv
Usage:  python src/link_counts.py [--sample N]   (N random items; default all)
"""
import argparse
import json
import time

import pandas as pd
import requests

from common import CACHE, RESULTS

OUT = CACHE / "links"
S = requests.Session()
S.headers["User-Agent"] = "entity-links-research/1.0"


def post(url, **data):
    """One request at a time, waiting as long as the server asks on 429."""
    time.sleep(0.5)
    for k in range(12):
        try:
            r = S.post(url, data=dict(data, format="json", formatversion=2), timeout=60)
            if r.status_code == 200 and "error" not in r.json():
                return r.json()
            time.sleep(float(r.headers.get("Retry-After", 5)) + 1)
        except (requests.RequestException, ValueError):
            time.sleep(min(2**k, 60))
    raise RuntimeError(f"giving up on {url}; rerun to resume")


def cached(lang):
    p = OUT / f"{lang}.jsonl"
    return {r["title"]: r for r in map(json.loads, open(p, encoding="utf-8"))} if p.exists() else {}


def fetch(lang, titles):
    done = cached(lang)
    todo = [t for t in dict.fromkeys(titles) if t not in done]
    extra = {"lllang": "en", "lllimit": 500} if lang == "es" else {}
    with open(OUT / f"{lang}.jsonl", "a", encoding="utf-8") as f:
        for i in range(0, len(todo), 50):
            d = post(f"https://{lang}.wikipedia.org/w/api.php", action="query", titles="|".join(todo[i:i + 50]),
                     prop="cirrusdoc|langlinks" if extra else "cirrusdoc", cdincludes="incoming_links", **extra)
            for p in d["query"]["pages"]:
                src = (p.get("cirrusdoc") or [{}])[0].get("source", {})
                en = next((x["title"] for x in p.get("langlinks", [])), None)
                row = {"title": p["title"], "links": src.get("incoming_links"), "en": en}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if i // 50 % 25 == 0:
                print(lang, i, "/", len(todo), time.strftime("%H:%M:%S"), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int)
    n = ap.parse_args().sample
    OUT.mkdir(parents=True, exist_ok=True)
    cov = pd.read_csv(RESULTS / "E25_coverage_entities.csv").dropna(subset=["qid"])
    ids = pd.read_csv(RESULTS / "E40_infinigram_v4_olmo-mix-1124_llama.csv").entity_id
    cov = cov[cov.entity_id.isin(ids)].drop_duplicates("qid").sample(frac=1, random_state=0).iloc[:n]
    fetch("es", cov.wiki_title)
    es, keep = cached("es"), set(cov.wiki_title)
    fetch("en", [r["en"] for t, r in es.items() if r["en"] and t in keep])
    en = cached("en")
    rows = []
    for q, t in zip(cov.qid, cov.wiki_title):
        r = es.get(t, {})
        rows.append({"qid": q, "links_es": r.get("links"), "in_en": bool(r.get("en")),
                     "links_en": en.get(r.get("en"), {}).get("links")})
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "E50_incoming_links.csv", index=False)
    print(d.describe().round(1).to_string())
    print("missing es", d.links_es.isna().sum(), "missing en", (d.in_en & d.links_en.isna()).sum())


if __name__ == "__main__":
    main()
