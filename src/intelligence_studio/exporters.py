"""M13 — Rapports (Markdown, DOCX, PDF) et visualisation interactive du Knowledge Graph."""

from __future__ import annotations

import html
import json
from pathlib import Path


def study_guide_markdown(guide: dict, title: str) -> str:
    L = [f"# {title}", ""]
    L += ["## Objectifs d'apprentissage", ""] + ([f"- {o['text']} _(source : {o['source']['document_name']}, {o['source']['location']})_"
                                                  for o in guide["learning_objectives"]] or [f"_{guide.get('objectives_note')}_"])
    L += ["", "## Concepts essentiels", "", ", ".join(guide["key_concepts"]) or "—", "", "## Résumés", ""]
    for p in guide["summaries"]:
        L += [f"### {p['title']}", ""] + [f"- {s['text']} `[{s['source']['chunk_id']} · {s['source']['location']}]`" for s in p["sentences"]] + [""]
    L += ["## Questions de révision", ""]
    for i, q in enumerate(guide["review_questions"], 1):
        L += [f"{i}. {q['question']}", f"   - Réponse de référence : {q['reference_answer']} `[{q['source']['chunk_id']}]`"]
    L += ["", "## Références", ""]
    refs = {}
    for p in guide["summaries"]:
        for s in p["sentences"]:
            refs[s["source"]["chunk_id"]] = s["source"]
    L += [f"- `{r['chunk_id']}` — {r['document_name']}, {r['location']}" for r in refs.values()]
    return "\n".join(L)


def write_markdown(text: str, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def markdown_to_docx(md: str, path: Path) -> Path:
    from docx import Document
    doc = Document()
    for line in md.splitlines():
        if line.startswith("# "):
            doc.add_heading(line[2:], 0)
        elif line.startswith("## "):
            doc.add_heading(line[3:], 1)
        elif line.startswith("### "):
            doc.add_heading(line[4:], 2)
        elif line.strip().startswith("- "):
            doc.add_paragraph(line.strip()[2:].replace("`", ""), style="List Bullet")
        elif line.strip():
            doc.add_paragraph(line.replace("`", ""))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    return Path(path)


def markdown_to_pdf(md: str, path: Path) -> Path:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
    st = getSampleStyleSheet()
    flow = []
    for line in md.splitlines():
        t = html.escape(line.replace("`", ""))
        if line.startswith("# "):
            flow.append(Paragraph(t[2:], st["Title"]))
        elif line.startswith("## "):
            flow.append(Paragraph(t[3:], st["Heading2"]))
        elif line.startswith("### "):
            flow.append(Paragraph(t[4:], st["Heading3"]))
        elif line.strip():
            flow.append(Paragraph(t, st["BodyText"]))
        else:
            flow.append(Spacer(1, 4))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(path), pagesize=A4, title="Study guide").build(flow)
    return Path(path)


COLORS = {"Document": "#1f4e79", "Concept": "#2e8b57", "Entity": "#c97a00", "Chunk": "#888888"}


def graph_html(sub, path: Path, title: str = "Knowledge Graph") -> Path:
    """Page HTML autonome (vis-network embarqué par pyvis si disponible, sinon JSON + rendu SVG minimal)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from pyvis.network import Network
        net = Network(height="760px", width="100%", directed=True, cdn_resources="in_line", heading=title)
        for n, a in sub.nodes(data=True):
            net.add_node(n, label=str(a.get("name") or a.get("title") or n)[:40], color=COLORS.get(a["label"], "#999"),
                         title=f"{a['label']} · {n}", shape="box" if a["label"] == "Document" else "dot",
                         size=25 if a["label"] == "Document" else 8 + min(20, int(a.get("df", 1))))
        for u, v, k, a in sub.edges(keys=True, data=True):
            net.add_edge(u, v, title=k, color="#bbbbbb" if k != "RELATED_TO" else "#d62728")
        net.save_graph(str(path))
    except Exception:
        nodes = [{"id": n, "label": a["label"], "name": a.get("name") or a.get("title")} for n, a in sub.nodes(data=True)]
        edges = [{"source": u, "target": v, "type": k} for u, v, k in sub.edges(keys=True)]
        path.write_text(f"<html><body><h3>{html.escape(title)}</h3><pre>{html.escape(json.dumps({'nodes': nodes, 'edges': edges}, ensure_ascii=False, indent=1))}</pre></body></html>",
                        encoding="utf-8")
    return path


def graph_png(sub, path: Path, title: str = "") -> Path:
    import networkx as nx
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    g = sub.to_undirected()
    pos = nx.spring_layout(g, seed=0, k=0.6)
    fig = Figure(figsize=(12, 9))          # canevas indépendant : ne change pas le backend du notebook (inline)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    for lbl, col in COLORS.items():
        ns = [n for n, a in g.nodes(data=True) if a.get("label") == lbl]
        nx.draw_networkx_nodes(g, pos, nodelist=ns, node_color=col, node_size=500 if lbl == "Document" else 120, ax=ax, label=lbl)
    nx.draw_networkx_edges(g, pos, alpha=0.25, ax=ax)
    nx.draw_networkx_labels(g, pos, {n: str(a.get("name") or a.get("title") or "")[:18] for n, a in g.nodes(data=True)}, font_size=7, ax=ax)
    ax.set_title(title)
    ax.axis("off")
    ax.legend(loc="lower left", fontsize=8)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    return Path(path)
