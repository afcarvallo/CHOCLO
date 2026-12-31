"""Knowledge-graph and multi-hop analyses with the ORIGINAL generation triplets (E26).

Inputs (src/data/): TRIPLETAS_ENTIDADES_{EUROPA,EEUU}.xlsx and TRIPLETAS_NUEVAS_ENTIDADES.xlsx (LATAM;
one triplet per row), and
entidades_tripletas_latam.xlsx (one row per entity with a list of triplets; complements LATAM).
Cells truncated by Excel's 32,767-character limit are recovered up to the last complete triplet.

Analyses:
  * coverage: benchmark entities with at least one triplet, by region x category;
  * entity graphs: triplets, distinct relations, internal chains (a triplet whose subject is the
    object of another triplet of the same entity), and links to other CHOCLO entities;
  * relation inventory (normalized relation strings), overall and by category;
  * grounding: for every Q/A pair, the triplets whose object matches the reference answer or the
    question (token overlap after normalization and stop-word removal); a pair is grounded if its
    grounding triplets cover >= 50% of the reference-answer tokens;
  * question structure: single-relation, compositional (>= 2 relations), or two-hop (a grounding
    triplet whose subject is the object of another triplet of the entity), and LATAM gaps by type
    for every model (entity-clustered bootstrap, as in E21).

Outputs: src/results/E26_original_*.csv
Usage:   python src/triplets_original.py
"""
import ast
import re
import unicodedata
from collections import Counter

import numpy as np
import pandas as pd

from common import DATA, MODEL_NAMES, RESULTS, SPANISH_STOP, complete_models, load, normalize_text
from multihop_models import gaps_by_type

REGION_FILE = {"LATAM": "LATAM", "Europe": "EUROPA", "USA": "EEUU"}
_STR = r"('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\")"
TRIPLE = re.compile(r"[\[(]\s*" + _STR + r"\s*,\s*" + _STR + r"\s*,\s*" + _STR + r"\s*[\])]")


def nk(s):
    s = unicodedata.normalize("NFKD", str(s).lower().strip())
    return " ".join("".join(c for c in s if not unicodedata.combining(c)).split())


def toks(s):
    return {w for w in normalize_text(s) if w not in SPANISH_STOP and len(w) > 1}


def parse_list(s):
    """A Python-literal list/tuple of triplets; falls back to regex for truncated cells."""
    s = str(s)
    if s in ("nan", "", "None"):
        return []
    try:
        v = ast.literal_eval(s)
        if isinstance(v, tuple) and len(v) == 3 and all(isinstance(x, str) for x in v):
            return [v]
        return [tuple(t) for t in v if isinstance(t, (list, tuple)) and len(t) == 3]
    except Exception:
        return [tuple(ast.literal_eval(x) for x in m) for m in TRIPLE.findall(s)]


# English relation names from the Q/A extraction, mapped onto the Spanish phrases of the
# original graphs. Applied only to relations that are snake_case or a single English word,
# so stored Spanish phrases are left as they are.
_PHRASE = {
    "is_a": "es", "is": "es", "was": "fue", "are": "son", "has": "tiene", "had": "tenia",
    "located_in": "se encuentra en", "found_in": "se encuentra en", "location": "ubicacion",
    "made_with": "hecho con", "made": "hecho", "includes": "incluye", "include": "incluye",
    "included": "incluye", "contains": "contiene",
    "belongs_to_family": "pertenece a", "belongs_to": "pertenece a", "belongs_to_order": "pertenece a",
    "belongs_to_genus": "pertenece a", "family": "pertenece a", "order": "pertenece a", "genus": "genero",
    "distributed_in": "se distribuye por", "distribution": "distribucion",
    "described_by": "fue descrita por", "described_in": "fue descrita en", "described_in_year": "fue descrita en",
    "described": "descrito por",
    "native_to": "originaria de", "endemic_to": "es endemica de", "is_endemic_to": "es endemica de",
    "habitat": "habita en", "habitat_in": "habita en", "found_in_habitat": "habita en",
    "associated_with_habitat": "habita en", "inhabits": "habita en",
    "born_in": "nacio en", "born_on": "fecha de nacimiento",
    "se_encuentra_en": "se encuentra en", "fecha_de_nacimiento": "fecha de nacimiento",
    "originaria_de": "originaria de", "originario_de": "originario de", "descrito_por": "descrito por",
    "full_name": "nombre completo", "common_name": "conocido como", "known_as": "conocido como",
    "also_known_as": "conocido como", "name": "nombre", "nickname": "apodo",
    "originates_from": "origen", "originated_in": "origen", "origin": "origen",
    "founded_in": "fue fundada en", "founded_by": "fue fundada por", "founded": "fue fundada",
    "cofounded": "cofundo", "published_in": "fue publicado en", "published": "publicado en",
    "celebrated_in": "se celebra en", "celebrated_on": "se celebra en", "celebrates": "celebra",
    "used_in": "se usa en", "used_for": "se usa para", "used_as": "se usa como", "used_by": "usado por",
    "used": "usado", "use": "uso", "uses": "usa",
    "has_characteristic": "tiene", "characterized_by": "se caracteriza por", "has_property": "tiene",
    "characteristic": "caracteristica", "part_of": "parte de",
    "grows_in": "crece en", "develops_in": "se desarrolla en", "developed": "desarrollado",
    "related_to": "relacionado con", "associated_with": "asociado con",
    "consumed_in": "se consume en", "popular_in": "popular en", "popularized": "popularizo",
    "typical_of": "tipico de", "typical_in": "tipico en",
    "created_by": "creado por", "created_in": "creado en", "created": "creado", "creator": "creador",
    "influenced_by": "influido por", "influenced": "influido por", "influences": "influye",
    "participated_in": "participo en", "directed_by": "dirigido por", "directed": "dirigido por",
    "received_award": "recibio premio", "received_recognition": "recibio reconocimiento",
    "awarded_in": "premiado en", "received": "recibio", "won": "gano", "awards": "premios",
    "produced_in": "producido en", "produced": "producido", "produces": "produce", "produce": "produce",
    "prepared_in": "preparado en", "occurred_in": "ocurrio en",
    "accompanied_with": "se acompana con", "accompanied_by": "se acompana con", "served_with": "se sirve con",
    "accompanies": "acompana", "classified_in": "clasificado en", "represents_order": "pertenece a",
    "conservation_status": "estado de conservacion", "status": "estado",
    "nationality": "nacionalidad", "profession": "profesion", "occupation": "ocupacion",
    "means": "significa", "symbolizes": "simboliza", "represents": "representa", "represent": "representa",
    "represented": "representado", "height": "altura", "purpose": "proposito", "country": "pais",
    "color": "color", "composed": "compuesto por", "role": "rol", "became": "se convirtio en",
    "event": "evento", "type": "tipo", "wrote": "escribio", "author": "autor", "genre": "genero",
    "formed": "formado por", "forms": "forma", "commemorates": "conmemora", "category": "categoria",
    "honors": "honra", "involves": "involucra", "caused": "causado por", "causes": "causa",
    "length": "longitud", "promotes": "promueve", "promoted": "promovido", "offers": "ofrece",
    "shape": "forma", "function": "funcion", "duration": "duracion", "organizes": "organiza",
    "organized": "organizado por", "studied": "estudio", "combines": "combina", "named": "llamado",
    "called": "llamado", "diameter": "diametro", "requires": "requiere", "features": "presenta",
    "featured": "presenta", "reflects": "refleja", "reflect": "refleja", "title": "titulo",
    "affected": "afectado por", "affects": "afecta", "size": "tamano", "performed": "interpreto",
    "provides": "proporciona", "plays": "juega", "interprets": "interpreta", "about": "sobre",
    "reason": "razon", "mentions": "menciona", "presents": "presenta", "date": "fecha",
    "year": "ano", "joined": "se unio a", "attracts": "atrae", "sponsors": "patrocina",
    "introduced": "introdujo", "replaced": "reemplazo", "established": "establecido en",
    "recorded": "grabado", "distribution": "distribucion", "objective": "objetivo",
    "exhibits": "exhibe", "member": "miembro", "etymology": "etimologia", "hosted": "fue sede de",
    "declared": "declarado", "examples": "ejemplos", "capacity": "capacidad",
    "during": "durante", "achieved": "logro", "designed": "disenado por", "allows": "permite",
    "tolerates": "tolera", "theme": "tema", "acquired": "adquirido", "position": "cargo",
    "initiated": "inicio", "inspired": "inspirado por", "record": "registro", "species": "especie",
    "climate": "clima", "connects": "conecta", "led": "lidero", "opened": "abierto en",
    "resembles": "se parece a", "bought": "compro", "width": "ancho", "defines": "define",
    "sings": "canta", "protagonist": "protagonista", "maintains": "mantiene",
    "ingredient": "ingrediente", "first": "primero", "altitude": "altitud", "held": "celebrado en",
    "started": "comenzo", "played": "jugo", "considered": "considerado", "can": "puede", "award": "premio",
}
_TOKEN = {
    "is": "es", "a": "", "an": "", "the": "", "was": "fue", "are": "son", "has": "tiene", "had": "tenia",
    "located": "ubicado", "location": "ubicacion", "in": "en", "of": "de", "to": "a", "from": "de",
    "with": "con", "by": "por", "for": "para", "on": "en", "at": "en", "as": "como",
    "made": "hecho", "belongs": "pertenece", "family": "familia", "order": "orden", "genus": "genero",
    "distributed": "distribuido", "described": "descrito", "native": "originario", "endemic": "endemico",
    "habitat": "habitat", "used": "usado", "celebrated": "celebrado", "published": "publicado",
    "characteristic": "caracteristica", "part": "parte", "grows": "crece", "born": "nacido",
    "full": "completo", "name": "nombre", "originates": "origina", "originated": "originado",
    "origin": "origen", "found": "encontrado", "founded": "fundado", "related": "relacionado",
    "associated": "asociado", "consumed": "consumido", "common": "comun", "known": "conocido",
    "also": "tambien", "created": "creado", "popular": "popular", "accompanied": "acompanado",
    "occurred": "ocurrido", "typical": "tipico", "received": "recibio", "award": "premio",
    "recognition": "reconocimiento", "produced": "producido", "directed": "dirigido", "served": "servido",
    "prepared": "preparado", "classified": "clasificado", "represents": "representa",
    "conservation": "conservacion", "status": "estado", "includes": "incluye", "nationality": "nacionalidad",
    "profession": "profesion", "occupation": "ocupacion", "and": "y", "or": "o",
}
_ENGLISH = set(_PHRASE) | set(_TOKEN)


def standardize_relation(rel):
    """Spanish phrase for a new-format relation; stored Spanish phrases pass through."""
    raw = "" if rel is None else str(rel).strip()
    key = nk(raw).replace(" ", "_")
    if not key:
        return raw
    new = ("_" in raw) or (key in _PHRASE and " " not in raw.strip() and not any(ord(c) > 127 for c in raw))
    if not new:
        return raw
    if key in _PHRASE:
        return _PHRASE[key]
    tokens = key.split("_")
    if not any(t in _ENGLISH for t in tokens):
        return " ".join(tokens)
    out = [(_TOKEN[t] if t in _TOKEN else t) for t in tokens]
    return " ".join(w for w in out if w)


def standardize_triplet(tr):
    s, rel, o = tr
    return (s, standardize_relation(rel), o)


def load_triplets_xlsx(path, region):
    """Stream an inline-string workbook. One triplet per row, or a list in the tripleta cell."""
    import zipfile
    from xml.etree import ElementTree as ET
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    graphs = {}
    with zipfile.ZipFile(path) as z, z.open("xl/worksheets/sheet1.xml") as f:
        header, row = None, {}
        for _, el in ET.iterparse(f, events=("end",)):
            if el.tag == ns + "c":
                ref = el.attrib.get("r", "")
                letter = "".join(ch for ch in ref if ch.isalpha())
                row[letter] = "".join(t.text or "" for t in el.iter(ns + "t"))
                el.clear()
            elif el.tag == ns + "row":
                if header is None:
                    letters = sorted(row, key=lambda L: (len(L), L))
                    header = {row[L]: L for L in letters}
                else:
                    ent = row.get(header.get("entidad", ""), "")
                    cat = row.get(header.get("categoria", ""), "")
                    cell = row.get(header.get("tripleta", ""), "")
                    if ent and cell:
                        key = f"{region}|{cat}|{nk(ent)}"
                        bucket = graphs.setdefault(key, set())
                        for tr in parse_list(cell):
                            bucket.add(tuple("" if x is None else str(x).strip() for x in tr))
                row = {}
                el.clear()
    return graphs


def load_triplets(suffix=""):
    graphs = {}
    for region, f in REGION_FILE.items():
        path = DATA / f"TRIPLETAS_ENTIDADES_{f}{suffix}.xlsx"
        if region == "LATAM" and not path.exists():
            path = DATA / f"TRIPLETAS_NUEVAS_ENTIDADES{suffix}.xlsx"
        t = pd.read_excel(path)
        for r in t.itertuples():
            for tr in parse_list(r.tripleta):
                graphs.setdefault(f"{region}|{r.categoria}|{nk(r.entidad)}", set()).add(tuple("" if x is None else str(x).strip() for x in tr))
    n = pd.read_excel(DATA / f"entidades_tripletas_latam{suffix}.xlsx")
    for r in n.itertuples():
        for tr in parse_list(r.tripleta):
            graphs.setdefault(f"LATAM|{r.categoria}|{nk(r.entidad)}", set()).add(tuple("" if x is None else str(x).strip() for x in tr))
    return {k: sorted(v) for k, v in graphs.items() if v}


def merge_supplement(graphs, path):
    """Union triplets extracted from Wikipedia text into the entity graphs."""
    import json
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            trips = [tuple(str(x) for x in t) for t in r.get("triplets", []) if len(t) == 3]
            if not trips:
                continue
            graphs[r["key"]] = sorted(set(graphs.get(r["key"], [])) | set(trips))
            n += len(trips)
    print("supplement:", n, "triplets on", sum(1 for _ in open(path, encoding="utf-8") if _.strip()), "entities", flush=True)
    return graphs


def load_standardized_v2():
    """Original graphs plus the newer triplets, with new relations rewritten as Spanish phrases."""
    graphs = {}
    files = [
        ("LATAM", DATA / "TRIPLETAS_NUEVAS_ENTIDADES_V2.xlsx"),
        ("Europe", DATA / "TRIPLETAS_ENTIDADES_EUROPA_V2.xlsx"),
        ("USA", DATA / "TRIPLETAS_ENTIDADES_EEUU_V2.xlsx"),
        ("LATAM", DATA / "entidades_tripletas_latam_V2.xlsx"),
    ]
    for region, path in files:
        print("reading", path.name, flush=True)
        part = load_triplets_xlsx(path, region)
        for k, v in part.items():
            graphs.setdefault(k, set()).update(v)
        print("  keys", len(part), "running entities", len(graphs), flush=True)
    out = {}
    for k, v in graphs.items():
        std = {standardize_triplet(t) for t in v if len(t) == 3}
        if std:
            out[k] = sorted(std)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="", help="'_V2' for the updated files (robustness analysis)")
    ap.add_argument("--prefix", default="E26_original")
    ap.add_argument("--supplement", default="", help="jsonl of extra triplets keyed like the entity graphs")
    ap.add_argument("--standardize", action="store_true",
                    help="use the V2 files with new relations mapped to Spanish phrases")
    args = ap.parse_args()
    models, _ = complete_models(verbose=False)
    d = load(models)
    qa = d.drop_duplicates(["entity_id", "pregunta"])[["entity_id", "region", "categoria", "entidad", "dificultad",
                                                        "pregunta", "respuesta"]]
    ents = qa.drop_duplicates("entity_id")[["entity_id", "region", "categoria", "entidad"]].copy()
    ents["key"] = ents.region + "|" + ents.categoria + "|" + ents.entidad.map(nk)
    if args.standardize:
        graphs = load_standardized_v2()
        orig = set(graphs)
    else:
        graphs = load_triplets(args.suffix)
        orig = set(load_triplets()) if args.suffix else set(graphs)
    if args.supplement:
        graphs = merge_supplement(graphs, args.supplement)
    matched_keys = set(ents.key) & set(graphs)
    print("entity graphs:", len(graphs), "| triplets:", sum(map(len, graphs.values())),
          "| matched entities:", len(matched_keys),
          "| matched triplets:", sum(len(graphs[k]) for k in matched_keys),
          "| added (no original triplets):", len(set(graphs) - orig), flush=True)
    ents["has"] = ents.key.isin(graphs)
    coverage = ents.groupby(["categoria", "region"]).has.mean().unstack()
    coverage.loc["all"] = ents.groupby("region").has.mean()

    names = {}
    for r in ents.itertuples():
        k = nk(r.entidad)
        if len(k) >= 4:
            names.setdefault(k, set()).add(r.entity_id)

    # Entity graphs.
    erows, rel_all = [], []
    for r in ents[ents.has].itertuples():
        g = graphs[r.key]
        own = nk(r.entidad)
        objs = {nk(o) for _, _, o in g}
        chains = sum(1 for s, _, _ in g if nk(s) != own and own not in nk(s) and nk(s) in objs)
        links = sum(1 for _, _, o in g if nk(o) in names and nk(o) != own)
        erows.append(dict(entity_id=r.entity_id, region=r.region, categoria=r.categoria, triplets=len(g),
                          relations=len({nk(x) for _, x, _ in g}), chains=chains, links=links))
        rel_all += [(r.region, r.categoria, nk(x)) for _, x, _ in g]
    eg = pd.DataFrame(erows)
    eg["has_chain"], eg["has_link"] = eg.chains > 0, eg.links > 0
    by_region = eg.groupby("region")[["triplets", "relations", "has_chain", "has_link"]].agg(["mean", "median"])
    by_cat = eg.groupby(["categoria", "region"])[["triplets", "relations", "has_chain"]].median().unstack()
    rc = Counter(x for _, _, x in rel_all)
    top = pd.DataFrame([(k, v, v / len(rel_all)) for k, v in rc.most_common(30)], columns=["relation", "count", "share"])
    rel_cat = pd.DataFrame([(c, ", ".join(f"{k} ({v})" for k, v in Counter(x for _, cc, x in rel_all if cc == c).most_common(6)))
                            for c in sorted({c for _, c, _ in rel_all})], columns=["category", "top_relations"])

    # Grounding and question structure.
    pre = {}
    for k, g in graphs.items():
        own = k.split("|", 2)[2]
        objs = {nk(o) for _, _, o in g}
        # Relation and object tokens together: some LATAM triplets store the value in the middle slot
        # (e.g., ('X', 'artista', 'ocupación')), so both slots are matched, identically for all regions.
        pre[k] = [(nk(rel), toks(o) | toks(rel), toks(s), nk(s) != own and own not in nk(s) and nk(s) in objs) for s, rel, o in g]
    key = dict(zip(ents.entity_id, ents.key))
    qrows = []
    for r in qa.itertuples():
        k = key[r.entity_id]
        if k not in pre:
            continue
        A = toks(r.respuesta)
        Q = toks(r.pregunta) - toks(r.entidad)
        grounding, cover = [], set()
        for rel, O, S, chained in pre[k]:
            if not O:
                continue
            ia, iq = len(O & A), len(O & Q)
            if ia and max(ia / len(O), ia / max(len(A), 1)) >= 0.5:
                grounding.append((rel, chained))
                cover |= (O | S) & A
            elif iq and iq / len(O) >= 0.5:
                grounding.append((rel, chained))
        cov = len(cover) / len(A) if A else 0.0
        nrel = len({x for x, _ in grounding})
        bridge = any(c for _, c in grounding)
        qrows.append(dict(entity_id=r.entity_id, pregunta=r.pregunta, region=r.region, categoria=r.categoria, added=k not in orig,
                          dificultad=r.dificultad, answer_coverage=cov, grounded=cov >= 0.5,
                          n_grounding=len(grounding), n_relations=nrel,
                          type="bridge" if bridge else ("multi" if nrel >= 2 else ("single" if nrel == 1 else "none"))))
    q = pd.DataFrame(qrows)
    br = q[q.grounded & (q.type == "bridge")]
    print("grounded", int(q.grounded.sum()), "of", len(q),
          "| two-hop", len(br), "| hard share", round(float((br.dificultad == "hard").mean()) if len(br) else 0, 3),
          flush=True)
    ground = q.groupby(["added", "region"] if args.suffix else "region").agg(questions=("grounded", "size"), grounded=("grounded", "mean"),
                                     answer_coverage=("answer_coverage", "mean"))
    ground_cat = q.groupby(["categoria", "region"]).grounded.mean().unstack()
    struct = q[q.grounded].groupby("dificultad").agg(grounding_triplets=("n_grounding", "mean"),
                                                    relations=("n_relations", "mean"),
                                                    multi=("n_relations", lambda x: (x >= 2).mean()))
    types = q[q.grounded].groupby(["type", "region"]).size().unstack()
    types_cat = q[q.grounded & (q.type == "bridge")].groupby("categoria").size() / q[q.grounded].groupby("categoria").size()

    qt = q[q.grounded & q.type.isin(["single", "multi", "bridge"])][["entity_id", "pregunta", "type"]]
    gaps = gaps_by_type(d, qt, b=1000)

    out = {"coverage": coverage, "graph_by_region": by_region, "graph_by_category": by_cat, "grounding": ground,
           "grounding_by_category": ground_cat, "question_structure": struct, "question_types": types,
           "twohop_share_by_category": types_cat.rename("share")}
    for k, v in out.items():
        v.to_csv(RESULTS / f"{args.prefix}_{k}.csv")
    top.to_csv(RESULTS / f"{args.prefix}_top_relations.csv", index=False)
    rel_cat.to_csv(RESULTS / f"{args.prefix}_relations_by_category.csv", index=False)
    q.to_csv(RESULTS / f"{args.prefix}_questions.csv.gz", index=False, compression="gzip")
    gaps.to_csv(RESULTS / f"{args.prefix}_multihop_models.csv", index=False)
    pd.set_option("display.width", 250)
    for k, v in out.items():
        print("==", k), print(v.round(3).to_string())
    print(top.head(15).round(3).to_string(index=False))
    print(gaps.set_index("model").filter(regex="gap_(eur|usa)$|^n_").round(2).T.to_string())


if __name__ == "__main__":
    main()
