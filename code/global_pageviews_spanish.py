"""Spanish-edition views for the global page-view sample, in the same 60-day window as the other editions.

Fixes the window mismatch of E30_global_pageviews_sample.csv (its Spanish column came from the earlier E13
window): Spanish views are refetched for 2026-08-03..2026-10-01 and the other editions are summed from the E30
cache; writes src/results/E31_global_pageviews_same_window.csv.
Usage: python src/global_pageviews_spanish.py
"""
import time
import urllib.parse

import numpy as np
import pandas as pd
import requests

from common import RESULTS

REST = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/es.wikipedia/all-access/user/{}/daily/20260803/20261001"
HEADERS = {"User-Agent": "CHOCLO-benchmark-research/1.0 (https://github.com/afcarvallo/CHOCLO)"}


def views(title):
    url = REST.format(urllib.parse.quote(title.replace(" ", "_"), safe=""))
    for wait in [1, 2, 4, 8, 16]:
        r = requests.get(url, headers=HEADERS, timeout=60)
        if r.status_code == 200:
            return sum(i["views"] for i in r.json()["items"])
        if r.status_code == 404:
            return 0
        time.sleep(wait)
    return np.nan


def main():
    """Spanish views refetched for the same window; other editions summed from the E30 cache without eswiki
    (the E30 total includes eswiki, but its cached Spanish lookups are unreliable)."""
    import json
    from common import CACHE
    views_c = json.loads((CACHE / "global_pageviews" / "views.json").read_text())
    sl = json.loads((CACHE / "global_pageviews" / "sitelinks.json").read_text())
    g = pd.read_csv(RESULTS / "E30_global_pageviews_sample.csv")
    g = g.merge(pd.read_csv(RESULTS / "E25_coverage_entities.csv")[["entity_id", "qid", "wiki_title"]], on="entity_id", how="left")
    g["non_spanish"] = g.qid.map(lambda q: sum((views_c.get(f"{s[:-4]}|{t}") or 0)
                                               for s, t in sl.get(str(q), {}).items() if s != "eswiki"))
    g["spanish"] = [views(t) if isinstance(t, str) else np.nan for t in g.wiki_title]
    g["all_editions"] = g.spanish + g.non_spanish
    g[["entity_id", "region", "categoria", "sitelinks", "spanish", "non_spanish", "all_editions"]].to_csv(
        RESULTS / "E31_global_pageviews_same_window.csv", index=False)
    med = g.groupby("region")[["spanish", "non_spanish", "all_editions", "sitelinks"]].median()
    med["share_spanish"] = g.assign(x=g.spanish / g.all_editions.where(g.all_editions > 0)).groupby("region").x.median()
    print(med.round(2))


if __name__ == "__main__":
    main()
