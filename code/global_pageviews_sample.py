"""All-edition page views for a stratified entity sample (last 60 days).

One in six of a 6-per-cell draw would be slow; this draws 6 entities per
region x category from entities that already have a Wikidata id.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from common import RESULTS

API = "https://www.wikidata.org/w/api.php"
HEADERS = {"User-Agent": "CHOCLO-benchmark-research/1.0 (https://github.com/afcarvallo/CHOCLO)"}
SKIP = {"commonswiki", "specieswiki", "metawiki", "wikidatawiki", "mediawikiwiki",
        "outreachwiki", "sourceswiki", "foundationwiki", "wikimaniawiki"}
OUT = Path(__file__).resolve().parent / "cache" / "global_pageviews"
SEED = 13


def get(url, **params):
    wait = 1
    for _ in range(6):
        r = requests.get(url, params=params, headers=HEADERS, timeout=60)
        if r.status_code == 200:
            return r.json()
        time.sleep(wait)
        wait = min(wait * 2, 30)
    raise RuntimeError(f"{url} {r.status_code}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cov = pd.read_csv(RESULTS / "E25_coverage_entities.csv")
    cov = cov[cov.qid.notna() & cov.qid.astype(str).str.startswith("Q")]
    rng = np.random.default_rng(SEED)
    parts = []
    for (region, cat), g in cov.groupby(["region", "categoria"]):
        idx = rng.choice(g.index.to_numpy(), size=min(6, len(g)), replace=False)
        parts.append(g.loc[idx])
    s = pd.concat(parts, ignore_index=True)
    print("sample", len(s), s.groupby("region").size().to_dict(), flush=True)

    sl_path = OUT / "sitelinks.json"
    sl = json.loads(sl_path.read_text()) if sl_path.exists() else {}
    todo = [q for q in s.qid.astype(str) if q not in sl]
    for i in range(0, len(todo), 40):
        batch = todo[i:i + 40]
        d = get(API, action="wbgetentities", ids="|".join(batch), props="sitelinks", format="json")
        for qid, ent in d.get("entities", {}).items():
            links = ent.get("sitelinks") or {}
            sl[qid] = {k: v.get("title") for k, v in links.items() if k not in SKIP and k.endswith("wiki")}
        sl_path.write_text(json.dumps(sl, ensure_ascii=False))
        time.sleep(0.2)
        print("sitelinks", i + len(batch), flush=True)

    # Group titles by language and fetch pageviews, caching by lang|title.
    v_path = OUT / "views.json"
    views = json.loads(v_path.read_text()) if v_path.exists() else {}
    dates = set()
    by_lang = {}
    for links in sl.values():
        for site, title in links.items():
            lang = site[:-4]  # strip 'wiki'
            by_lang.setdefault(lang, set()).add(title)
    jobs = [(lang, t) for lang, titles in by_lang.items() for t in titles if f"{lang}|{t}" not in views]
    print("pageview lookups", len(jobs), "langs", len(by_lang), flush=True)
    # batch 20 titles per language
    from collections import defaultdict
    pending = defaultdict(list)
    for lang, title in jobs:
        pending[lang].append(title)
    done_n = 0
    for lang, titles in pending.items():
        url = f"https://{lang}.wikipedia.org/w/api.php"
        for i in range(0, len(titles), 20):
            batch = titles[i:i + 20]
            try:
                d = get(url, action="query", prop="pageviews", titles="|".join(batch),
                        pvipdays=60, redirects=1, format="json", formatversion=2)
            except Exception as e:
                print("skip", lang, str(e)[:80], flush=True)
                for t in batch:
                    views[f"{lang}|{t}"] = None
                continue
            pages = {p.get("title"): p for p in d.get("query", {}).get("pages", [])}
            redir = {x["from"]: x["to"] for x in d.get("query", {}).get("redirects", [])}
            norm = {x["from"]: x["to"] for x in d.get("query", {}).get("normalized", [])}
            for t in batch:
                canon = redir.get(norm.get(t, t), norm.get(t, t))
                pv = (pages.get(canon) or pages.get(t) or {}).get("pageviews") or {}
                vals = [v for v in pv.values() if isinstance(v, int)]
                dates.update(k for k, v in pv.items() if isinstance(v, int))
                views[f"{lang}|{t}"] = sum(vals) if vals else 0
            done_n += len(batch)
            if done_n % 200 < 20:
                v_path.write_text(json.dumps(views))
                print("views", done_n, "/", len(jobs), flush=True)
            time.sleep(0.15)
    v_path.write_text(json.dumps(views))
    if dates:
        print("date window", min(dates), max(dates), flush=True)

    rows = []
    for r in s.itertuples():
        links = sl.get(str(r.qid), {})
        total = 0
        n_ed = 0
        for site, title in links.items():
            lang = site[:-4]
            val = views.get(f"{lang}|{title}")
            if val:
                total += val
                n_ed += 1
        rows.append(dict(entity_id=r.entity_id, region=r.region, categoria=r.categoria,
                         spanish_60d=r.pageviews_60d, global_60d=total, editions_with_views=n_ed,
                         sitelinks=r.sitelinks))
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "E30_global_pageviews_sample.csv", index=False)
    print(out.groupby("region")[["spanish_60d", "global_60d"]].median().round(1), flush=True)
    print("n", len(out), "zero global", int((out.global_60d == 0).sum()), flush=True)


if __name__ == "__main__":
    main()
