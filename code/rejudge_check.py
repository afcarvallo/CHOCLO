"""Diagnose the re-judging used for the GPT-5.5 comparison (Table 4) and test it with other judges.

(a) Reasoning effort: the GPT-5.5 re-judging ran GPT-5-mini with reasoning_effort="minimal". We re-score
    250 answers per model with the default reasoning effort and compare with the full-benchmark judge and
    with the minimal-effort re-judging.
(b) Other judges: for 30 questions per region x category x difficulty cell of the GPT-5.5 subsample
    (1,890 questions x 5 models), answers are scored by gpt-4o-2024-08-06 and Llama-3.3-70B-Instruct.

Outputs: src/results/E32_rejudge_effort.csv, E32_gpt55_other_judges.csv
Usage:   python src/rejudge_check.py
"""
import os

import numpy as np
import pandas as pd

from common import CACHE, RESULTS
from openai_eval import JUDGE_PROMPT, parse_score, read, run

SEED = 13
OAI = "https://api.openai.com/v1/chat/completions"
OR = "https://openrouter.ai/api/v1/chat/completions"
REGIONS = ["LATAM", "Europe", "USA"]


def jobs(df, model, params, tag):
    return [{"id": f"{tag}|{r.jid}", "model": model, "params": params,
             "prompt": JUDGE_PROMPT.format(question=r.pregunta, reference=r.respuesta, answer=r.answer)}
            for r in df.itertuples()]


def scores(path, tag):
    j = read(path)
    j = j[j.id.str.startswith(tag + "|")].copy()
    j["jid"] = j.id.str.split("|", n=1).str[1]
    j["score"] = j.text.map(parse_score)
    return j.set_index("jid").score


def main():
    s = pd.read_csv(RESULTS / "E12_openai_subsample_scores.csv").dropna(subset=["answer"])
    out = CACHE / "openai"
    ko, kr = os.environ["OPENAI_API_KEY"], os.environ["OPENROUTER_API_KEY"]

    # (a) default reasoning effort
    a = s.groupby("model", group_keys=False).apply(lambda g: g.sample(min(len(g), 250), random_state=SEED))
    pa = out / "rejudge_effort_default.jsonl"
    run(jobs(a, "gpt-5-mini", {}, "def"), pa, ko, 16, OAI)
    a["default_effort"] = a.jid.map(scores(pa, "def"))
    eff = a.groupby("model")[["original_judge", "judge", "default_effort"]].mean().mul(100)
    eff["n"] = a.groupby("model").size()
    eff["rho_default_vs_original"] = a.groupby("model").apply(lambda g: g[["default_effort", "original_judge"]].corr("spearman").iloc[0, 1])
    eff["rho_default_vs_minimal"] = a.groupby("model").apply(lambda g: g[["default_effort", "judge"]].corr("spearman").iloc[0, 1])
    eff.rename(columns={"original_judge": "full_benchmark_judge", "judge": "minimal_effort_rejudge"}).to_csv(RESULTS / "E32_rejudge_effort.csv")
    print(eff.round(3).to_string(), flush=True)

    # (b) other judges on a 30-per-cell subsample
    q = s[["qid", "region", "categoria", "dificultad"]].drop_duplicates("qid")
    q = q.groupby(["region", "categoria", "dificultad"], group_keys=False).apply(lambda g: g.sample(min(len(g), 30), random_state=SEED))
    b = s[s.qid.isin(q.qid)].copy()
    rows = []
    for tag, model, url, key, params in [("j2", "gpt-4o-2024-08-06", OAI, ko, {"temperature": 0}),
                                         ("j3", "meta-llama/llama-3.3-70b-instruct", OR, kr, {"temperature": 0})]:
        p = out / f"gpt55_other_judges_{tag}.jsonl"
        run(jobs(b, model, params, tag), p, key, 16, url)
        b[tag] = b.jid.map(scores(p, tag))
    for judge in ["judge", "j2", "j3"]:
        m = b.groupby(["model", "region"])[judge].mean().unstack().mul(100)
        for model, x in m.iterrows():
            rows.append(dict(judge={"judge": "GPT-5-mini (re-judging)", "j2": "gpt-4o-2024-08-06", "j3": "Llama-3.3-70B"}[judge],
                             model=model, LATAM=x.LATAM, Europe=x.Europe, USA=x.USA, gap_eur=x.LATAM - x.Europe,
                             gap_usa=x.LATAM - x.USA, ratio_usa=x.LATAM / x.USA, questions=b.qid.nunique()))
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "E32_gpt55_other_judges.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
