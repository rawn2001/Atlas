import { api } from "../api.js";
import { AGENTS, domain, esc, fmt, icon } from "../ui.js";

export async function render(el, _p, ctx) {
  const d = await api.get("/api/dashboard");
  const first = (d.user.full_name || "").split(" ")[0];
  const k = d.kaggle || {};
  const m = d.models || {};
  const hour = new Date().getHours();
  const hello = hour < 12 ? "Bonjour" : hour < 18 ? "Bon après-midi" : "Bonsoir";
  const domTotal = Object.values(d.by_domain).reduce((a, b) => a + b, 0) || 1;
  const flow = ["supervisor", "research", "rerank_qc", "knowledge_graph", "reasoning", "generate", "verify"];

  el.innerHTML = `
  <section class="hero fade-in">
    <div class="row" style="align-items:flex-start;gap:24px">
      <div style="flex:1">
        <div class="chip" style="margin-bottom:12px">${icon("spark")} Run Kaggle <span class="mono">${esc(k.run_id || "—")}</span> importé</div>
        <h1>${hello} ${esc(first)}, <span class="grad-text">que voulez-vous comprendre aujourd'hui ?</span></h1>
        <p>${fmt.n(d.counts.documents - d.counts.my_uploads)} documents déjà traités sur Kaggle (OCR DeepSeek inclus) sont prêts à être interrogés.
        Ajoutez vos propres fichiers : ils passent par tout le pipeline et rejoignent le graphe de connaissances.</p>
        <div class="row wrap" style="margin-top:18px">
          <a class="btn primary" href="#/chat">${icon("chat")} Poser une question</a>
          <a class="btn" href="#/upload">${icon("upload")} Importer un document</a>
          <a class="btn ghost" href="#/graph">${icon("graph")} Explorer les relations</a>
        </div>
      </div>
    </div>
  </section>

  <section class="grid g6">
    ${kpi(d.counts.documents, "Documents", `${d.counts.my_uploads} importé(s) par vous`)}
    ${kpi(d.counts.chunks, "Passages indexés", "chunks M2 · bge-m3 + BM25")}
    ${kpi((d.counts.pages || 0) + (d.counts.slides || 0), "Pages & diapositives", `${fmt.n(d.counts.pages)} p. · ${fmt.n(d.counts.slides)} diapos`)}
    ${kpi(d.counts.ocr_chunks, "Passages avec OCR", "DeepSeek-OCR (Kaggle)")}
    ${kpi((d.counts.concepts || 0) + (d.counts.entities || 0), "Concepts & entités", "extraits du corpus")}
    ${kpi(d.counts.graph_edges, "Relations du graphe", `${fmt.n(d.counts.graph_nodes)} nœuds`)}
  </section>

  <section class="card">
    <div class="card-h"><h3>Le pipeline multi-agents</h3><span class="chip">${icon("layers")} orchestré par ${esc(m.engine === "langgraph" ? "LangGraph" : m.engine)}</span></div>
    <div class="pipeline">
      ${flow.map((n, i) => `${i ? `<div class="pipe-arrow">${icon("chev")}</div>` : ""}
        <div class="pipe-node"><div class="ic">${icon(AGENTS[n].ic)}</div><b>${AGENTS[n].name}</b><span>${AGENTS[n].role}</span></div>`).join("")}
    </div>
  </section>

  <section class="grid" style="grid-template-columns:1.2fr 1fr 1fr">
    <div class="card">
      <div class="card-h"><h3>Résultats mesurés (Kaggle T4×2)</h3><a href="#/evaluation" class="chip clickable">Détails</a></div>
      ${metric("MRR recherche hybride + reranking", k.mrr)}
      ${metric("Questions ayant une réponse", k.answered_rate)}
      ${metric("Fidélité aux sources", k.faithfulness)}
      ${metric("Citations vers le bon document", k.citation_doc_precision)}
      ${metric("Refus des questions hors corpus", k.ooc_refusal)}
      <p class="faint" style="font-size:12px;margin:10px 0 0">Benchmark séparé calibration / validation / évaluation (39 questions évaluées).</p>
    </div>
    <div class="card">
      <div class="card-h"><h3>Corpus par domaine</h3></div>
      <div class="col" style="gap:10px">
        ${Object.entries(d.by_domain).sort((a, b) => b[1] - a[1]).map(([dm, n]) => `
          <div><div class="row" style="justify-content:space-between;font-size:13px"><span class="row" style="gap:8px"><span class="dot" style="background:${domain(dm).color}"></span>${esc(domain(dm).label)}</span><b>${n}</b></div>
          <div class="bar" style="margin-top:6px"><i style="width:${(n / domTotal) * 100}%;background:${domain(dm).color}"></i></div></div>`).join("")}
      </div>
    </div>
    <div class="card">
      <div class="card-h"><h3>Modèles actifs sur ce PC</h3><a href="#/system" class="chip clickable">Système</a></div>
      ${model("Embeddings", m.embedder, m.embedder_device, m.embedder_is_fallback)}
      ${model("Reranker", m.reranker, m.reranker_device, m.reranker_is_fallback)}
      ${model("LLM", m.llm, "Ollama", m.llm_is_fallback)}
      ${model("OCR (corpus)", "DeepSeek-OCR", "exécuté sur Kaggle", false)}
    </div>
  </section>

  <section class="grid g2">
    <div class="card">
      <div class="card-h"><h3>Questions à essayer</h3></div>
      <div class="grid g2" style="gap:10px">
        ${d.suggestions.slice(0, 6).map((s) => `<button class="suggest" data-q="${esc(s.q)}"><span>${esc(s.q)}</span><small>${esc(s.hint)}</small></button>`).join("")}
      </div>
    </div>
    <div class="card">
      <div class="card-h"><h3>Activité récente</h3></div>
      ${d.conversations.length ? d.conversations.map((c) => `<div class="list-item" data-conv="${c.id}">${icon("chat")}<div style="flex:1;min-width:0"><div style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${esc(c.title)}</div><small class="faint">${fmt.ago(c.updated_at)}</small></div></div>`).join("")
        : `<p class="muted">Aucune conversation pour l'instant.</p>`}
      ${d.quiz_history.length ? `<div class="section-t">Derniers quiz</div><div class="row wrap">${d.quiz_history.slice(0, 6).map((q) =>
        `<span class="chip"><span class="dot ${q.score / q.total >= .7 ? "good" : q.score / q.total >= .4 ? "warn" : "bad"}"></span>${q.score}/${q.total} · ${fmt.ago(q.at)}</span>`).join("")}</div>` : ""}
    </div>
  </section>`;

  el.querySelectorAll("[data-q]").forEach((b) => b.onclick = () => { sessionStorage.setItem("atlas.prefill", b.dataset.q); ctx.navigate("#/chat"); });
  el.querySelectorAll("[data-conv]").forEach((b) => b.onclick = () => ctx.navigate(`#/chat/${b.dataset.conv}`));
}

const kpi = (v, l, s) => `<div class="card kpi fade-in"><div class="v">${fmt.n(v)}</div><div class="l">${esc(l)}</div><div class="s">${esc(s)}</div></div>`;
const metric = (l, v) => `<div class="metric-row"><span>${esc(l)}</span><div class="bar"><i style="width:${(v || 0) * 100}%"></i></div><b>${v == null ? "—" : fmt.dec(v, 3)}</b></div>`;
const model = (l, name, dev, fb) => `<div class="row" style="padding:7px 0;border-bottom:1px solid var(--line)"><span class="dot ${fb ? "warn" : "good"}"></span>
  <div style="flex:1;min-width:0"><div style="font-size:13px;font-weight:600">${esc(l)}</div><div class="faint" style="font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${esc(name || "—")}</div></div>
  <span class="chip">${esc(String(dev || "").startsWith("cuda") ? "GPU " + dev : dev || "CPU")}</span></div>`;
