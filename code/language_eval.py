"""Prompting-language robustness: the same stratified questions asked in Spanish and in English.

Sample: 50 questions per region x category x difficulty (3,150). Questions and reference answers are translated
into English with gpt-4o-2024-08-06 (entity names kept). The four models answer both versions through OpenRouter
with the same answer prompt (temperature 0), so the language is the only difference; the main judge
(Llama-3.3-70B, temperature 0) scores every answer against the reference in the same language.
Outputs: src/results/E41_language_*.csv (cache: src/cache/language/)
Usage:   nohup python src/language_eval.py > src/logs/language_eval.log 2>&1 &
"""
import json
import os

import numpy as np
import pandas as pd

from common import CACHE, RESULTS, complete_models, load
from llama_full_judge import JUDGE, URL as OR_URL
from openai_eval import JUDGE_PROMPT, parse_score, read, run

SEED = 13
OAI = "https://api.openai.com/v1/chat/completions"
MODELS = {"DeepSeek-V3.1": "deepseek/deepseek-chat-v3.1", "GPT-4o-mini": "openai/gpt-4o-mini-2024-07-18",
          "Gemma-3-4B": "google/gemma-3-4b-it", "Qwen2.5-7B": "qwen/qwen-2.5-7b-instruct"}
ANSWER = {"es": "Responde la siguiente pregunta de forma breve y precisa, en español. Si no sabes la respuesta, da tu mejor estimación.\nPregunta: {q}",
          "en": "Answer the following question briefly and precisely, in English. If you do not know the answer, give your best guess.\nQuestion: {q}"}
TRANSLATE = ('Translate this Spanish question and its reference answer into English. Keep proper names, place names, and '
             'local terms as they are, and do not add information. Return JSON {{"question": ..., "answer": ...}}.\n'
             'Question: {q}\nAnswer: {a}')
OUT = CACHE / "language"
REGIONS = ["LATAM", "Europe", "USA"]


def sample():
    p = OUT / "sample.csv"
    if p.exists():
        return pd.read_csv(p)
    models, _ = complete_models(verbose=False)
    d = load(models[:1]).drop_duplicates(["region", "entity_id", "pregunta"])
    s = (d.groupby(["region", "categoria", "dificultad"], group_keys=False)
         .apply(lambda g: g.sample(min(len(g), 50), random_state=SEED)))
    s = s[["region", "categoria", "dificultad", "entity_id", "entidad", "pregunta", "respuesta"]].reset_index(drop=True)
    s["qid"] = [f"q{i}" for i in range(len(s))]
    s.to_csv(p, index=False)
    return s


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ko, kr = os.environ["OPENAI_API_KEY"], os.environ["OPENROUTER_API_KEY"]
    s = sample()
    print("questions:", len(s), flush=True)
    # 1) translation
    tp = OUT / "translations.jsonl"
    run([{"id": r.qid, "model": "gpt-4o-2024-08-06", "params": {"temperature": 0, "response_format": {"type": "json_object"}},
          "prompt": TRANSLATE.format(q=r.pregunta, a=r.respuesta)} for r in s.itertuples()], tp, ko, 16, OAI)
    t = read(tp)
    tr = {}
    for i, txt in zip(t.id, t.text):
        try:
            j = json.loads(txt)
            tr[i] = (j["question"], j["answer"])
        except Exception:
            pass
    s["q_en"] = s.qid.map(lambda i: tr.get(i, (None, None))[0])
    s["a_en"] = s.qid.map(lambda i: tr.get(i, (None, None))[1])
    s = s.dropna(subset=["q_en", "a_en"])
    s.to_csv(OUT / "sample_translated.csv", index=False)
    # 2) answers in both languages
    ap = OUT / "answers.jsonl"
    jobs = []
    for name, mid in MODELS.items():
        for lang, col in [("es", "pregunta"), ("en", "q_en")]:
            jobs += [{"id": f"{name}|{lang}|{r.qid}", "model": mid, "params": {"temperature": 0, "max_tokens": 200},
                      "prompt": ANSWER[lang].format(q=getattr(r, col))} for r in s.itertuples()]
    run(jobs, ap, kr, 32, OR_URL)
    a = read(ap)
    a[["model", "lang", "qid"]] = a.id.str.split("|", expand=True)
    a = a.rename(columns={"text": "answer"})[["model", "lang", "qid", "answer"]].merge(s, on="qid")
    # 3) judging (reference and question in the same language as the answer)
    jp = OUT / "judge_llama.jsonl"
    run([{"id": f"{r.model}|{r.lang}|{r.qid}", "model": JUDGE, "params": {"temperature": 0, "provider": {"sort": "price"}},
          "prompt": JUDGE_PROMPT.format(question=r.pregunta if r.lang == "es" else r.q_en,
                                        reference=r.respuesta if r.lang == "es" else r.a_en, answer=r.answer)}
         for r in a.dropna(subset=["answer"]).itertuples()], jp, kr, 32, OR_URL)
    j = read(jp)
    a["score"] = (a.model + "|" + a.lang + "|" + a.qid).map(dict(zip(j.id, j.text.map(parse_score))))
    a.to_csv(RESULTS / "E41_language_scores.csv.gz", index=False, compression="gzip")
    # 4) analysis: regional gaps per language, and the change in the gap (entity-clustered bootstrap)
    rng = np.random.default_rng(SEED)
    rows = []
    for m, g in a.dropna(subset=["score"]).groupby("model"):
        g = g.assign(s=100 * g.score)
        cell = g.groupby(["entity_id", "region", "lang"]).s.agg(["sum", "size"]).reset_index()
        ents = cell.entity_id.unique()
        cell["i"] = cell.entity_id.map({e: i for i, e in enumerate(ents)})

        def stat(w):
            c = cell.assign(S=cell["sum"] * w[cell.i.values], N=cell["size"] * w[cell.i.values])
            mean = c.groupby(["lang", "region"])[["S", "N"]].sum().pipe(lambda x: x.S / x.N).unstack()
            out = {f"{l}_{r}": mean.loc[l, r] for l in ["es", "en"] for r in REGIONS}
            for ref in ["Europe", "USA"]:
                for l in ["es", "en"]:
                    out[f"gap_{ref}_{l}"] = mean.loc[l, "LATAM"] - mean.loc[l, ref]
                out[f"change_{ref}"] = out[f"gap_{ref}_en"] - out[f"gap_{ref}_es"]
            return out

        est = stat(np.ones(len(ents)))
        boots = pd.DataFrame([stat(rng.multinomial(len(ents), np.full(len(ents), 1 / len(ents))).astype(float)) for _ in range(1000)])
        row = dict(model=m, **est)
        for k in [c for c in est if c.startswith(("gap_", "change_"))]:
            row[f"{k}_lo"], row[f"{k}_hi"] = boots[k].quantile([0.025, 0.975])
            row[f"{k}_p"] = min(1.0, 2 * min((boots[k] <= 0).mean(), (boots[k] >= 0).mean()))
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "E41_language_gaps.csv", index=False)
    cat = a.dropna(subset=["score"]).groupby(["lang", "categoria", "region"]).score.mean().mul(100).unstack()
    cat["gap_Europe"], cat["gap_USA"] = cat.LATAM - cat.Europe, cat.LATAM - cat.USA
    cat.to_csv(RESULTS / "E41_language_category.csv")
    pd.set_option("display.width", 250)
    print(res.filter(regex=r"^(model|es_|en_|gap_\w+_(es|en)$|change_(Europe|USA)(_p)?$)").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
