# CHOCLO: A Cross-Cultural Benchmark for Large Language Models

CHOCLO is an entity-centered benchmark of culturally grounded factual knowledge about
Latin America, with Europe and the USA as contrastive regions. All questions and answers
are in Spanish.

| Region | Entities | Q/A pairs |
|---|---:|---:|
| LATAM (18 countries) | 34,818 | 104,847 |
| Europe | 17,401 | 52,196 |
| USA | 15,385 | 46,161 |

## Contents

```
data/
  benchmark/           choclo_{latam,europe,usa}.csv  question, reference answer, entity, country, category, difficulty
  model_outputs/       Score_<model>_<region>.csv.gz  answers and scores of DeepSeek-V3.1, GPT-4o-mini,
                                                      Gemma-3-4B, Qwen2.5-7B (lexical, embedding, GPT-5-mini judge)
  gpt55_subsample/     GPT-5.5 and the four models on a stratified 9,450-question subsample, re-judged
                       by GPT-5-mini (rejudged_score) and Llama-3.3-70B (llama_score)
  human_validation/    1,832 judgments of 1,021 LATAM Q/A pairs by 17 annotators (A01-A17)
  human_judge/         120 model answers rated by 3 annotators (H1-H3) with the LLM-judge score
  popularity/          Spanish Wikipedia page views (all regions) and web hit counts (LATAM)
  qa_validation_regions/  150 Q/A pairs balanced across regions, labeled by 3 annotators (V1-V3)
  relevance_audit/     210 entities (70 per region), cultural-relevance labels by 3 annotators (R1-R3)
  triplets_sample/     subject-relation-object triplets for the Q/A pairs of a stratified sample of
                       2,100 entities (100 per region x category), used for the KG and multi-hop analyses
  additional_judges/   scores of two further judges (gpt-4o-2024-08-06 and the open-weight
                       Llama-3.3-70B-Instruct) on a stratified subsample and on the 120 human-rated answers
code/                  analysis scripts (Python 3.10) and the annotation app
  gpu_probe/           hidden-state probes of Gemma-3-4B and Qwen2.5-7B (needs a GPU), with its input bundle
results/               CSV outputs behind every table and figure in the paper (E0-E50)
  E36_llama_full_scores.csv.gz  scores of the main judge, Llama-3.3-70B-Instruct (temperature 0), for all
                       questions and models; joined on model, region, entity_id (region|category|entity), question
```

Annotators are identified only by anonymous IDs. Entity names come from Wikipedia and Wikidata.

## LLM judges

The **main judge of the paper is Llama-3.3-70B-Instruct** (`results/E36_llama_full_scores.csv.gz`). The `score_gpt`
column of `data/model_outputs/` holds the earlier GPT-5-mini scores, kept for the judge comparison. The analysis code
uses the Llama scores by default; set `CHOCLO_JUDGE=gpt` to use GPT-5-mini instead.

## Reproducing the analyses

```bash
pip install -r code/requirements.txt
mkdir -p code/data code/cache/embeddings
cp data/model_outputs/*.csv.gz data/popularity/web_hits_latam.csv code/data/
cp code/gpu_probe/bundle/entities.csv code/cache/embeddings/
cd code
python experiments.py      # E0-E11: regional, composition, category, difficulty, popularity, judge analyses
python make_tables.py      # LaTeX tables, from the CSV files in results/
python table3_judges.py ../tables/gaps.tex ../tables/gaps.tex   # adds the GPT-5-mini column of Table 3
```

Scripts that call an API or a GPU model cache their raw responses locally; those caches are not included, but the
outputs behind the paper are in `results/`.

### Additional analyses

| ID | Script | Analysis |
|---|---|---|
| E18 | `validation_regions.py` | Q/A validation balanced across regions |
| E19 | `relevance_audit.py` | cultural relevance of sampled entities |
| E20 | `triplets_from_qa.py` | triplet structure of the questions (relations, connectivity) |
| E21 | `multihop_models.py` | single-relation, compositional, and two-hop questions by model |
| E22-E23 | `second_judge.py` | additional judges (`--judge meta-llama/llama-3.3-70b-instruct --provider openrouter --tag E23_open_judge`) |
| E24, E47 | `gpu_probe/extract_hidden.py`, `gpu_probe/probe_hidden.py` | linear probes on the evaluated models' own hidden states, including KEEN-style entity tokens |
| E25, E39 | `wiki_coverage.py`, `figure_mechanism.py` | Wikipedia coverage (language editions, article length) |
| E28 | `triplets_original.py` | knowledge graph and multi-hop analyses with the generation triplets |
| E29 | `rag_pilot.py`, `rag_pilot_llama.py` | answers with the Wikipedia article in the prompt |
| E30, E34 | `robustness_extra.py`, `probe_baselines.py` | robustness checks and predictor baselines |
| E30, E31 | `global_pageviews_sample.py`, `global_pageviews_spanish.py` | page views in all language editions |
| E31, E32, E35 | `judge_variance.py`, `rejudge_check.py`, `judge_current_humans.py` | stability of the GPT-5-mini judge |
| E33 | `chile_category.py` | gaps without Chile |
| E36-E38 | `llama_full_judge.py`, `judge_comparison.py`, `llama_retest.py` | main judge, comparison of judges, test-retest |
| E40, E43, E44 | `infinigram_counts.py`, `infinigram_analysis.py`, `infinigram_cross_corpus.py` | pre-training frequency |
| E41 | `language_eval.py` | the same questions asked in Spanish and English |
| E45 | `control_analyses.py` | matched comparison, generation statistics, embedding signal |
| E50 | `link_counts.py`, `pagerank_analysis.py` | PageRank and incoming links in Wikipedia vs. entity scores |

The hidden-state probe runs on a GPU machine: `python gpu_probe/extract_hidden.py --model google/gemma-3-4b-it --tag gemma`
followed by `python gpu_probe/probe_hidden.py --tag gemma --target Gemma-3-4B` (and the same with
`Qwen/Qwen2.5-7B-Instruct`, tag `qwen`). Its inputs are in `code/gpu_probe/bundle/`.

`openai_eval.py` (GPT-5.5 subsample) and `embeddings.py` (text-embedding-3-large entity
embeddings, used by `probe.py`) call the OpenAI API and need `OPENAI_API_KEY`; their outputs
are already included in `data/` and `results/`. `pageviews.py` queries the Wikimedia API.
`triplets_from_qa.py` and `second_judge.py` also call LLM APIs (OpenAI / OpenRouter); their outputs are
included in `data/triplets_sample/`, `data/additional_judges/`, and `results/`.

## Column reference (model outputs)

`entidad` entity · `pais` country · `categoria` category · `dificultad` difficulty
(FÁCIL / INTERMEDIA / DIFÍCIL) · `pregunta` question · `respuesta` reference answer ·
`respuesta_gpt5` model answer · `score_lexico` overlap score · `score_embedding` embedding
similarity · `score_gpt` GPT-5-mini judge score (graded 0-1; see *LLM judges* for the main judge). The paper's lexical metric
(normalized token F1) is computed by `code/common.py`.

## License

Data (Q/A pairs, triplets, model outputs, scores, annotations): CC BY-SA 4.0, since the Q/A pairs derive from Wikipedia text (CC BY-SA). Code: MIT.

`results/E50_pagerank_entities.csv` is an extract (CHOCLO items only) of the [danker](https://github.com/athalhammer/danker) PageRank
dataset by Andreas Thalhammer and Jörn Hees, release 2026-12-11, all Wikipedia editions, CC BY-SA 3.0.
