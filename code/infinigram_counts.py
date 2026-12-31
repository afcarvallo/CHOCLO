"""Pre-training frequency of each CHOCLO entity from infini-gram (exact n-gram counts in a public corpus).

For each entity name (parenthetical qualifiers removed), the counts of three case variants (as written, lower
case, title case) are summed. Corpus: OLMo-mix-1124 (default) or Dolma v1.7. Resumable cache.
Outputs: src/cache/infinigram/<index>.jsonl; src/results/E40_infinigram_<index>.csv (entity_id, count)
Usage:  nohup python src/infinigram_counts.py --index v4_olmo-mix-1124_llama > src/logs/infinigram.log 2>&1 &
"""
import argparse
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

from common import CACHE, RESULTS

API = "https://api.infini-gram.io/"
SMALL = {"de", "del", "la", "las", "los", "el", "y", "en", "da", "do", "dos", "das", "di", "von", "van", "of", "the"}
_lock = threading.Lock()


def variants(name):
    base = re.sub(r"\s*\(.*?\)\s*", " ", str(name)).strip()
    title = " ".join(w if w.lower() in SMALL and i else w[:1].upper() + w[1:] for i, w in enumerate(base.split()))
    return list(dict.fromkeys(v for v in [base, base.lower(), title] if v))


def count(index, q):
    for attempt in range(8):
        try:
            r = requests.post(API, json={"index": index, "query_type": "count", "query": q}, timeout=60)
            if r.status_code == 200:
                d = r.json()
                if "count" in d:
                    return d["count"], bool(d.get("approx"))
                if "error" in d and "too many" not in d["error"].lower():
                    return None, False
        except requests.RequestException:
            pass
        time.sleep(min(30, 2 ** attempt))
    return None, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="v4_olmo-mix-1124_llama")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--per-cell", type=int, default=None, help="stratified sample: entities per region x category")
    args = ap.parse_args()
    ents = pd.read_csv(CACHE / "embeddings" / "entities.csv")[["entity_id", "region", "categoria", "entidad"]]
    if args.per_cell:
        ents = ents.groupby(["region", "categoria"], group_keys=False).apply(
            lambda g: g.sample(min(len(g), args.per_cell), random_state=13)).reset_index(drop=True)
    out = CACHE / "infinigram"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.index}.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["q"]] = r["count"]
    queries = sorted({v for n in ents.entidad for v in variants(n)} - set(done))
    print(f"entities {len(ents):,} | queries cached {len(done):,} | to run {len(queries):,}", flush=True)
    with ThreadPoolExecutor(args.workers) as ex, open(path, "a", encoding="utf-8") as f:
        futs = {ex.submit(count, args.index, q): q for q in queries}
        for n, fut in enumerate(as_completed(futs), 1):
            q = futs[fut]
            c, approx = fut.result()
            if c is None:
                continue
            with _lock:
                f.write(json.dumps({"q": q, "count": c, "approx": approx}, ensure_ascii=False) + "\n")
                done[q] = c
            if n % 5000 == 0:
                f.flush()
                print(f"  {n:,}/{len(queries):,}", flush=True)
    ents["count"] = [sum(done.get(v, 0) for v in variants(n)) if all(v in done for v in variants(n)) else None
                     for n in ents.entidad]
    ents.to_csv(RESULTS / f"E40_infinigram_{args.index}.csv", index=False)
    print("entities with counts:", int(ents["count"].notna().sum()), flush=True)


if __name__ == "__main__":
    main()
