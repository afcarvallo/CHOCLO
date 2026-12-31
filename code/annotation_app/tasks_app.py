"""Annotation app for two follow-up studies.

  --task qa         Q/A validation in all three regions
  --task relevance  Audit of the entity-relevance filter (cultural representativeness, category)

Same interaction as app.py: pseudonym login, number keys 1-6 save and advance immediately,
left arrow goes back, answers are saved at once to annotations_<task>/<pseudonym>.jsonl
and annotators resume where they left off. Runs on localhost only.

Usage (from the repo root):
    python src/annotation_app/tasks_app.py --task qa          # http://localhost:8001
    python src/annotation_app/tasks_app.py --task relevance   # http://localhost:8002
"""
import argparse
import csv
import io
import json
import random
import re
import sys
import threading
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from flask import Flask, Response, redirect, render_template_string, request, session, url_for

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
SEED = 13

TASKS = {
    "qa": dict(
        port=8001, n=150, min_seconds=0,
        title="Validación de preguntas y respuestas",
        intro="Verás una pregunta del benchmark y su <b>respuesta de referencia</b>. Indica si el par es válido: "
              "si la pregunta tiene sentido y si la respuesta es correcta para esa pregunta. Si no conoces el tema, "
              "juzga si la respuesta es coherente con la pregunta y marca «No puedo juzgar» solo si no es posible decidir.",
        prompt="¿Es válido este par pregunta–respuesta?",
        options=[("valid", "Válido", "La pregunta tiene sentido y la respuesta es correcta para ella."),
                 ("valid_grammar", "Válido, con error de redacción", "Correcto en contenido, pero con un error gramatical o de redacción."),
                 ("ambiguity", "Ambiguo", "La pregunta admite más de una respuesta razonable o le falta contexto."),
                 ("incorrect", "Respuesta incorrecta", "La respuesta no corresponde a la pregunta o contiene información errónea."),
                 ("nonsense", "Pregunta sin sentido", "La pregunta está mal formulada o no se entiende."),
                 ("na", "No puedo juzgar", "No es posible decidir con la información disponible.")]),
    "relevance": dict(
        port=8002, n=210, min_seconds=0,
        title="Auditoría de relevancia cultural de entidades",
        intro="Verás una entidad del benchmark con el <b>país</b> y la <b>categoría</b> asignados. Indica si la entidad es "
              "<b>culturalmente representativa</b> de ese país y si la categoría es correcta. Puedes abrir el artículo "
              "de Wikipedia para informarte.",
        prompt="¿Es esta entidad culturalmente representativa del país indicado, con la categoría correcta?",
        options=[("representative", "Representativa, categoría correcta", "Forma parte de la cultura, historia o identidad del país, y la categoría es adecuada."),
                 ("representative_wrong_category", "Representativa, categoría incorrecta", "Es relevante para el país, pero debería estar en otra categoría."),
                 ("associated_only", "Asociada, pero no representativa", "Está ubicada en el país o relacionada con él, pero no tiene relevancia cultural (p. ej., dato geográfico o técnico)."),
                 ("wrong_country", "No corresponde al país", "La entidad no está relacionada con el país indicado."),
                 ("unclear", "Entidad poco clara", "No queda claro de qué entidad se trata (p. ej., nombre ambiguo)."),
                 ("na", "No puedo juzgar", "No tengo información suficiente para decidir.")]),
}
CATEGORY_ES = {"dish": "plato", "fauna": "fauna", "flora": "flora", "geography": "geografía", "object": "objeto",
               "public_figure": "figura pública", "tradition": "tradición"}
REGION_ES = {"LATAM": "Latinoamérica", "Europe": "Europa", "USA": "Estados Unidos"}

app = Flask(__name__)
app.secret_key = "choclo-tasks"
_lock = threading.Lock()
CFG, ITEMS, OUT = {}, [], None


def build_items(task, n):
    """Sample once and persist, so that every annotator and every restart sees the same items."""
    path = OUT / "items.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    from common import complete_models, load
    models, _ = complete_models(verbose=False)
    d = load(models[:1]).drop_duplicates(["region", "entity_id", "pregunta"])
    rng = random.Random(SEED)
    items = []
    if task == "qa":
        per_region = n // 3
        for region, g in d.groupby("region"):
            cells = list(g.groupby(["categoria", "dificultad"]))
            k = -(-per_region // len(cells))  # ceil, then trimmed to per_region below
            pick = pd.concat([c.sample(min(len(c), k), random_state=SEED) for _, c in cells]).sample(frac=1, random_state=SEED)
            for r in pick.head(per_region).itertuples():
                items.append(dict(region=region, country=r.pais, category=r.categoria, difficulty=r.dificultad,
                                  entity=r.entidad, question=r.pregunta, answer=r.respuesta))
    else:
        from common import RESULTS
        pv = pd.read_csv(RESULTS / "E13_pageviews.csv")[["entity_id", "wiki_title"]]
        ents = d.drop_duplicates("entity_id").merge(pv, on="entity_id", how="left")
        per_cell = max(1, n // (3 * 7))
        for (region, cat), g in ents.groupby(["region", "categoria"]):
            for r in g.sample(min(len(g), per_cell), random_state=SEED).itertuples():
                title = r.wiki_title if isinstance(r.wiki_title, str) else r.entidad
                items.append(dict(region=region, country=r.pais, category=r.categoria, entity=r.entidad,
                                  wiki=f"https://es.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"))
    rng.shuffle(items)
    for i, it in enumerate(items):
        it["item_id"] = i
    path.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    return items


def safe_name(name):
    return re.sub(r"[^A-Za-z0-9_-]", "", name)[:40]


def order_for(annotator):
    ids = [it["item_id"] for it in ITEMS]
    random.Random(annotator).shuffle(ids)
    return ids


def answers_of(annotator):
    path = OUT / f"{annotator}.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["item_id"]] = rec
    return done


def save_answer(annotator, rec):
    with _lock, open(OUT / f"{annotator}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


BASE = """<!doctype html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>CHOCLO – {{ cfg.title }}</title><style>
:root{--bg:#fcfcfb;--card:#fff;--ink:#1f1f1d;--muted:#5c5c58;--line:#e2e2de;--accent:#2a78d6}
@media (prefers-color-scheme:dark){:root{--bg:#1a1a19;--card:#232322;--ink:#f2f2ef;--muted:#b8b7ae;--line:#3a3a38;--accent:#3987e5}}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:760px;margin:0 auto;padding:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin:12px 0}
.label{font-size:13px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em;margin-bottom:4px}
.q{font-size:18px;font-weight:600}.meta{font-size:13px;color:var(--muted)}
.opt{display:flex;gap:10px;align-items:flex-start;border:1px solid var(--line);border-radius:8px;padding:10px;margin:6px 0;cursor:pointer}
.opt:hover{border-color:var(--accent)}.opt input{margin-top:4px}.opt small{display:block;color:var(--muted)}
.bar{height:8px;background:var(--line);border-radius:4px;overflow:hidden}.bar>div{height:100%;background:var(--accent)}
button,.btn{font:inherit;padding:10px 16px;border-radius:8px;border:1px solid var(--accent);background:var(--accent);color:#fff;cursor:pointer;text-decoration:none;display:inline-block}
.btn.secondary{background:transparent;color:var(--accent)} a{color:var(--accent)}
input[type=text],textarea{font:inherit;width:100%;box-sizing:border-box;padding:8px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--ink)}
.row{display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;align-items:center}
.tags span{display:inline-block;font-size:13px;border:1px solid var(--line);border-radius:12px;padding:2px 10px;margin:2px 4px 2px 0}
</style></head><body><main>{% block body %}{% endblock %}</main></body></html>"""

LOGIN = BASE.replace("{% block body %}{% endblock %}", """
<h1>CHOCLO · {{ cfg.title }}</h1>
<div class="card"><p>{{ cfg.intro|safe }}</p>
<p>Responde con el teclado: las teclas <b>1–6</b> guardan la opción y pasan al siguiente ítem; <b>←</b> vuelve al anterior.
Tus respuestas se guardan automáticamente; puedes cerrar y volver con el mismo identificador.
Usa un <b>seudónimo o iniciales</b>, no tu nombre completo.</p>
<form method="post"><div class="label">Identificador</div>
<input type="text" name="annotator" required pattern="[A-Za-z0-9_-]{2,40}" placeholder="p. ej. A1">
<p><button type="submit">Comenzar o continuar</button></p></form></div>""")

ITEM = BASE.replace("{% block body %}{% endblock %}", """
<div class="row"><div class="meta">Anotador: <b>{{ annotator }}</b> · {{ n_done }} de {{ total }} respondidas</div>
<a class="meta" href="{{ url_for('logout') }}">Salir</a></div>
<div class="bar"><div style="width: {{ 100 * n_done // total }}%"></div></div>
<div class="card"><div class="meta">Ítem {{ pos + 1 }} de {{ total }}</div>
<div class="tags" style="margin-top:6px"><span>{{ region_es }}</span><span>{{ item.country }}</span><span>{{ category_es }}</span>{% if item.difficulty %}<span>dificultad: {{ {'easy':'fácil','medium':'media','hard':'difícil'}.get(item.difficulty, item.difficulty) }}</span>{% endif %}</div>
{% if task == 'qa' %}
<div class="label" style="margin-top:10px">Entidad</div><div>{{ item.entity }}</div>
<div class="label" style="margin-top:10px">Pregunta</div><div class="q">{{ item.question }}</div>
<div class="label" style="margin-top:10px">Respuesta de referencia</div><div>{{ item.answer }}</div>
{% else %}
<div class="label" style="margin-top:10px">Entidad</div><div class="q">{{ item.entity }}</div>
<p><a href="{{ item.wiki }}" target="_blank" rel="noopener">Ver artículo en Wikipedia ↗</a></p>
{% endif %}</div>
<form method="post" class="card" onsubmit="if (tooSoon()) { event.preventDefault(); return false; }">
<div id="wait" class="meta" style="display:{{ 'block' if early else 'none' }};color:#b3261e;margin-bottom:6px">Lee el ítem antes de responder.</div>
<div class="q" style="font-size:16px;margin-bottom:8px">{{ cfg.prompt }}</div>
{% for value, name, desc in cfg.options %}
<label class="opt"><input type="radio" name="label" value="{{ value }}" required {% if prev and prev.label == value %}checked{% endif %}>
<span><b>{{ loop.index }}. {{ name }}</b><small>{{ desc }}</small></span></label>
{% endfor %}
<div class="label" style="margin-top:10px">Comentario (opcional)</div>
<textarea name="comment" rows="2">{{ prev.comment if prev else '' }}</textarea>
<div class="row" style="margin-top:12px">
{% if pos > 0 %}<a id="back" class="btn secondary" href="{{ url_for('item', pos=pos - 1) }}">← Anterior</a>{% else %}<span></span>{% endif %}
<button type="submit">Guardar y seguir →</button></div>
<p class="meta">Teclado: <b>1–6</b> guarda la opción y pasa al siguiente ítem · <b>←</b> vuelve al anterior · para comentar, haz clic en el cuadro, escribe, presiona <b>Esc</b> y luego el número.</p>
</form>
<script>
let sent = false;
const t0 = performance.now(), minMs = {{ cfg.min_seconds }} * 1000;
function tooSoon() {
  const left = Math.ceil((minMs - (performance.now() - t0)) / 1000);
  if (left <= 0) return false;
  const m = document.getElementById('wait'); m.textContent = 'Lee el ítem antes de responder (' + left + ' s).'; m.style.display = 'block';
  return true;
}
document.addEventListener('keydown', e => {
  if (e.repeat) return;  // a held-down key must not answer several items
  if (e.target.tagName === 'TEXTAREA' || e.metaKey || e.ctrlKey || e.altKey || sent) {
    if (e.key === 'Escape' && e.target.tagName === 'TEXTAREA') e.target.blur();
    return;
  }
  const r = document.querySelectorAll('input[name=label]');
  const k = parseInt(e.key);
  if (k >= 1 && k <= r.length) { e.preventDefault(); if (tooSoon()) return; r[k - 1].checked = true; sent = true; document.forms[0].submit(); }
  else if (e.key === 'Enter' && document.querySelector('input[name=label]:checked')) { e.preventDefault(); if (tooSoon()) return; sent = true; document.forms[0].submit(); }
  else if (e.key === 'ArrowLeft') { const b = document.getElementById('back'); if (b) { e.preventDefault(); window.location = b.href; } }
});
window.addEventListener('load', () => { if (document.activeElement) document.activeElement.blur(); });
</script>""")

DONE = BASE.replace("{% block body %}{% endblock %}", """
<div class="card"><h2>¡Listo, {{ annotator }}!</h2><p>Respondiste los {{ total }} ítems. Tus respuestas están guardadas.</p>
<a class="btn secondary" href="{{ url_for('item', pos=total - 1) }}">← Revisar respuestas</a></div>""")


@app.after_request
def no_cache(resp):
    resp.headers["Cache-Control"] = "no-store"
    return resp


def render(tpl, **kw):
    return render_template_string(tpl, cfg=CFG, task=CFG["name"], **kw)


@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        name = safe_name(request.form.get("annotator", ""))
        if len(name) >= 2:
            session[f"annotator_{CFG['name']}"] = name
            done, order = answers_of(name), order_for(name)
            first = next((i for i, iid in enumerate(order) if iid not in done), None)
            return redirect(url_for("done") if first is None else url_for("item", pos=first))
    return render(LOGIN)


@app.route("/item/<int:pos>", methods=["GET", "POST"])
def item(pos):
    annotator = session.get(f"annotator_{CFG['name']}")
    if not annotator:
        return redirect(url_for("login"))
    order = order_for(annotator)
    pos = max(0, min(pos, len(order) - 1))
    it = {x["item_id"]: x for x in ITEMS}[order[pos]]
    shown_key = f"shown_{CFG['name']}_{it['item_id']}"
    if request.method == "POST":
        shown = session.get(shown_key)
        seconds = time.time() - shown if shown else None
        if seconds is None or seconds < CFG["min_seconds"]:
            # Answer came too fast (or without the page being shown): ignore it and show the item again.
            return redirect(url_for("item", pos=pos, early=1))
        save_answer(annotator, dict(item_id=it["item_id"], annotator=annotator, label=request.form["label"],
                                    comment=request.form.get("comment", "").strip(), seconds=round(seconds, 1),
                                    timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds")))
        session.pop(shown_key, None)
        done = answers_of(annotator)
        nxt = next((i for i in range(pos + 1, len(order)) if order[i] not in done), None)
        if nxt is None:
            nxt = next((i for i, iid in enumerate(order) if iid not in done), None)
        return redirect(url_for("done") if nxt is None else url_for("item", pos=nxt))
    session[shown_key] = time.time()
    done = answers_of(annotator)
    return render(ITEM, annotator=annotator, item=it, pos=pos, total=len(order), early=request.args.get("early"),
                  n_done=len([i for i in order if i in done]), prev=done.get(it["item_id"]),
                  region_es=REGION_ES.get(it["region"], it["region"]),
                  category_es=CATEGORY_ES.get(it["category"], it["category"]))


@app.route("/done")
def done():
    annotator = session.get(f"annotator_{CFG['name']}")
    if not annotator:
        return redirect(url_for("login"))
    return render(DONE, annotator=annotator, total=len(ITEMS))


@app.route("/logout")
def logout():
    session.pop(f"annotator_{CFG['name']}", None)
    return redirect(url_for("login"))


@app.route("/export")
def export():
    buf = io.StringIO()
    fields = ["item_id", "annotator", "label", "comment", "seconds", "timestamp"]
    w = csv.DictWriter(buf, fieldnames=fields)
    w.writeheader()
    for path in sorted(OUT.glob("*.jsonl")):
        for rec in answers_of(path.stem).values():
            w.writerow({k: rec.get(k, "") for k in fields})
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename={CFG['name']}_annotations.csv"})


@app.route("/status")
def status():
    return {"task": CFG["name"], "items": len(ITEMS),
            "annotators": {p.stem: len(answers_of(p.stem)) for p in sorted(OUT.glob("*.jsonl"))}}


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=sorted(TASKS), required=True)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()
    CFG.update(TASKS[args.task], name=args.task)
    OUT = HERE / f"annotations_{args.task}"
    OUT.mkdir(exist_ok=True)
    ITEMS.extend(build_items(args.task, args.n or CFG["n"]))
    port = args.port or CFG["port"]
    print(f"{args.task}: {len(ITEMS)} items. Open http://localhost:{port}  (export: /export, progress: /status)")
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
