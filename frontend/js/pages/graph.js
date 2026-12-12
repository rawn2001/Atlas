// Knowledge Graph : relations entre documents (base de connaissances), explorateur de concepts, base Neo4j.
import { api } from "../api.js";
import { conceptNetwork, documentNetwork } from "../graphviz.js";
import { domain, domains, empty, esc, fmt, icon, toast } from "../ui.js";

let net = null, poll = null;
export function unmount() { if (net) { net.destroy(); net = null; } clearInterval(poll); poll = null; }

export async function render(el, [tab = "documents"], ctx) {
  el.innerHTML = `
    <div class="row wrap">
      <div class="tabs" style="width:560px">
        <button class="tab" data-t="documents">Relations entre documents</button><button class="tab" data-t="concepts">Explorateur de concepts</button><button class="tab" data-t="neo4j">Base Neo4j</button>
      </div><span class="spacer"></span><div id="g-stats" class="row wrap"></div>
    </div>
    <div id="g-body"></div>`;
  const tabs = { documents: docsTab, concepts: conceptsTab, neo4j: neo4jTab };
  const open = (t) => {
    unmount(); el.querySelectorAll("[data-t]").forEach((x) => x.classList.toggle("on", x.dataset.t === t));
    history.replaceState(null, "", `#/graph/${t}`); tabs[t](el.querySelector("#g-body"), ctx);
  };
  el.querySelectorAll("[data-t]").forEach((x) => x.onclick = () => open(x.dataset.t));
  open(tabs[tab] ? tab : "documents");
}

async function docsTab(box, ctx) {
  box.innerHTML = `<div class="graph-wrap"><div class="net with-side" id="net"></div>
    <div class="graph-side" id="side"></div>
    <div class="legend">${Object.entries(domains).map(([k, v]) => `<span class="chip"><span class="dot" style="background:${v.color}"></span>${v.label}</span>`).join("")}
      <span class="chip">— concepts partagés</span><span class="chip" style="color:var(--cite)">— passages similaires (bge-m3)</span></div></div>`;
  const data = await api.get("/api/graph/overview");
  const st = data.stats || {};
  document.querySelector("#g-stats").innerHTML = `<span class="chip">${fmt.n(st.nodes)} nœuds</span><span class="chip">${fmt.n(st.edges)} relations</span><span class="chip">${data.edges.length} liens document ↔ document</span>`;
  const scores = data.edges.map((e) => e.score).sort((a, b) => b - a);
  let minScore = scores[Math.min(scores.length - 1, Math.max(0, Math.round(data.nodes.length * 1.6)))] || 0;
  const side = box.querySelector("#side");
  const intro = () => {
    side.innerHTML = `<h3>Comment vos documents sont liés</h3>
      <p class="muted" style="font-size:13px">Chaque bulle est un document (taille = nombre de passages). Un lien apparaît quand deux documents partagent des concepts
      spécifiques (pondérés par leur rareté) ou contiennent des passages sémantiquement proches selon bge-m3.</p>
      <label class="field" style="margin-top:10px">Force minimale des liens : <b id="ms">${minScore.toFixed(1)}</b>
      <input type="range" id="min" min="0" max="${Math.ceil(scores[0] || 1)}" step="0.5" value="${minScore}"></label>
      <div class="section-t">Liens les plus forts</div>
      ${data.edges.slice(0, 8).map((e) => `<div class="list-item" data-e="${e.source}|${e.target}" style="padding:8px;align-items:flex-start"><div style="flex:1;min-width:0;font-size:12.5px">
        <b>${esc(t(e.source))}</b> ↔ <b>${esc(t(e.target))}</b><div class="faint">${e.shared_concepts} concepts · ${esc(e.examples.slice(0, 3).join(", "))}</div></div></div>`).join("")}`;
    side.querySelector("#min").oninput = (ev) => { minScore = +ev.target.value; side.querySelector("#ms").textContent = minScore.toFixed(1); draw(); };
    side.querySelectorAll("[data-e]").forEach((x) => x.onclick = () => { const [a, b] = x.dataset.e.split("|"); edgeInfo(data.edges.find((e) => e.source === a && e.target === b)); });
  };
  const t = (id) => data.nodes.find((n) => n.id === id)?.title || id;
  const edgeInfo = (e) => {
    side.innerHTML = `<button class="btn sm ghost" id="back">← Retour</button>
      <h3 style="margin-top:10px">${esc(t(e.source))}<br><span class="faint">↔</span> ${esc(t(e.target))}</h3>
      <div class="row wrap" style="margin:10px 0"><span class="chip">${e.shared_concepts} concepts partagés</span><span class="chip">score ${fmt.dec(e.score, 1)}</span>
      ${e.similar_chunks ? `<span class="chip" style="color:var(--cite)">${e.similar_chunks} passages similaires · cos ${fmt.dec(e.max_cosine, 2)}</span>` : ""}</div>
      <div class="section-t">Concepts communs (les plus spécifiques d'abord)</div>
      <div class="row wrap" style="gap:6px">${e.examples.map((x) => `<span class="chip clickable" data-c="${esc(x)}">${esc(x)}</span>`).join("")}</div>
      <div class="row wrap" style="margin-top:16px"><button class="btn sm primary" id="cmp">${icon("chat")} Comparer ces deux documents</button></div>`;
    side.querySelector("#back").onclick = intro;
    side.querySelectorAll("[data-c]").forEach((x) => x.onclick = () => { sessionStorage.setItem("atlas.concept", x.dataset.c); ctx.navigate("#/graph/concepts"); });
    side.querySelector("#cmp").onclick = () => {
      sessionStorage.setItem("atlas.sources", JSON.stringify([e.source, e.target]));
      sessionStorage.setItem("atlas.prefill", `Quels sont les points communs et les différences entre « ${t(e.source)} » et « ${t(e.target)} » ?`);
      ctx.navigate("#/chat");
    };
  };
  const draw = () => {
    if (net) net.destroy();
    net = documentNetwork(box.querySelector("#net"), data, { minScore, onNode: (id) => ctx.navigate(`#/document/${id}`), onEdge: edgeInfo });
  };
  intro(); draw();
}

async function conceptsTab(box, ctx) {
  const pre = sessionStorage.getItem("atlas.concept") || "OSPF"; sessionStorage.removeItem("atlas.concept");
  box.innerHTML = `<div class="toolbar"><div class="search">${icon("search")}<input class="input" id="cq" value="${esc(pre)}" placeholder="Un concept : OSPF, transformer, virtualisation…"></div>
    <button class="btn primary" id="go">${icon("search")} Explorer</button></div>
    <div class="grid" style="grid-template-columns:1fr 1.2fr;margin-top:16px;align-items:start"><div id="cres" class="col"></div>
    <div class="graph-wrap" style="height:560px"><div class="net" id="cnet"></div></div></div>`;
  const go = async () => {
    const q = box.querySelector("#cq").value.trim(); if (!q) return;
    const res = await api.get(`/api/graph/concepts?q=${encodeURIComponent(q)}`);
    const out = box.querySelector("#cres");
    if (!res.length) { out.innerHTML = empty("Concept introuvable", "Essayez un autre terme ou une abréviation.", "search"); if (net) net.destroy(); return; }
    out.innerHTML = res.slice(0, 4).map((c) => `<div class="card fade-in"><div class="card-h"><h3>${esc(c.name)}</h3><span class="badge">${esc(c.kind)}</span></div>
      ${c.aliases?.length ? `<div class="faint" style="font-size:12.5px;margin:-6px 0 10px">Alias : ${esc(c.aliases.slice(0, 6).join(", "))}</div>` : ""}
      <div class="section-t" style="margin-top:0">Documents (${c.documents.length})</div>
      <div class="col" style="gap:4px">${c.documents.map((d) => `<a class="list-item" style="padding:7px 10px" href="#/document/${d.document_id}">${icon("file")}<span style="font-size:13px">${esc(d.title)}</span></a>`).join("")}</div>
      ${c.neighbors.length ? `<div class="section-t">Concepts reliés</div><div class="row wrap" style="gap:6px">${c.neighbors.map((n) => `<span class="chip clickable" data-n="${esc(n.name)}" title="${n.rel_type}${n.npmi ? " · NPMI " + n.npmi : ""}">${n.rel_type === "RELATED_TO" ? "⟶ " : ""}${esc(n.name)}</span>`).join("")}</div>` : ""}
      </div>`).join("");
    out.querySelectorAll("[data-n]").forEach((x) => x.onclick = () => { box.querySelector("#cq").value = x.dataset.n; go(); });
    const c = res[0];
    const nodes = [{ id: c.id, label: c.kind, name: c.name, df: 10, documents: c.documents.length },
      ...c.neighbors.map((n) => ({ id: n.concept, label: "Concept", name: n.name, df: 4 })),
      ...c.documents.map((d) => ({ id: "doc:" + d.document_id, label: "Document", name: d.title }))];
    const edges = [...c.neighbors.map((n) => ({ source: c.id, target: n.concept, type: n.rel_type, npmi: n.npmi })),
      ...c.documents.map((d) => ({ source: "doc:" + d.document_id, target: c.id, type: "MENTIONS_DOC" }))];
    if (net) net.destroy();
    net = conceptNetwork(box.querySelector("#cnet"), { nodes, edges }, { onNode: (n) => { if (n.shape === "box") ctx.navigate(`#/document/${String(n.id).slice(4)}`); else { box.querySelector("#cq").value = n.label.replace(/\n/g, " "); go(); } } });
  };
  box.querySelector("#go").onclick = go;
  box.querySelector("#cq").onkeydown = (e) => e.key === "Enter" && go();
  go();
}

async function neo4jTab(box, ctx) {
  const docs = await ctx.getDocs();
  box.innerHTML = `<div class="grid" style="grid-template-columns:.9fr 1.1fr;align-items:start">
    <div class="col"><div class="card" id="n-status"><div class="skeleton" style="height:120px"></div></div>
      <div class="card"><div class="card-h"><h3>Modèle de données</h3></div>
        <div class="faint" style="font-size:12.5px;line-height:1.8">
        <b>Nœuds</b> : Document, Section, Page, Slide, Chunk, Concept, Entity, Table, Image<br>
        <b>Relations</b> : HAS_CHUNK, HAS_PAGE, HAS_SLIDE, HAS_SECTION, CONTAINS, NEXT, MENTIONS, RELATED_TO, CO_OCCURS_WITH (NPMI, statistique),
        SIMILAR_TO (cosinus bge-m3), REFERENCES, DUPLICATE_OF, <b style="color:var(--accent-2)">SHARES_CONCEPTS_WITH</b> (Document ↔ Document)</div></div></div>
    <div class="card"><div class="card-h"><h3>Requêtes Cypher sur la base</h3><span class="chip">exécutées en direct sur Neo4j</span></div>
      <div class="row wrap" style="gap:8px"><select class="input" id="qn" style="flex:1;min-width:240px"></select>
        <select class="input hidden" id="pa" style="width:200px"></select><select class="input hidden" id="pb" style="width:200px"></select>
        <input class="input hidden" id="pn" placeholder="concept (ex. OSPF)" style="width:180px"><button class="btn primary" id="run">${icon("play")} Exécuter</button></div>
      <pre class="cypher" id="cy" style="margin-top:12px"></pre><div id="qres" style="margin-top:12px"></div></div></div>`;
  const opts = docs.map((d) => `<option value="${d.document_id}">${esc(d.title)}</option>`).join("");
  box.querySelector("#pa").innerHTML = opts; box.querySelector("#pb").innerHTML = opts;
  box.querySelector("#pb").selectedIndex = Math.min(1, docs.length - 1);
  const queries = await api.get("/api/neo4j/queries");
  const qn = box.querySelector("#qn");
  qn.innerHTML = queries.map((q) => `<option value="${q.name}">${esc(q.title)}</option>`).join("");
  const sync = () => {
    const q = queries.find((x) => x.name === qn.value);
    box.querySelector("#cy").textContent = q.cypher.replace(/ (MATCH|RETURN|WHERE|ORDER|CALL|UNION|WITH)/g, "\n$1");
    box.querySelector("#pa").classList.toggle("hidden", !q.params.includes("doc_a"));
    box.querySelector("#pb").classList.toggle("hidden", !q.params.includes("doc_b"));
    box.querySelector("#pn").classList.toggle("hidden", !q.params.includes("name"));
  };
  qn.onchange = sync; sync();
  box.querySelector("#run").onclick = async () => {
    const out = box.querySelector("#qres"); out.innerHTML = `<div class="row muted"><span class="spinner"></span> Requête en cours…</div>`;
    try {
      const r = await api.post("/api/neo4j/query", { name: qn.value, params: { doc_a: box.querySelector("#pa").value, doc_b: box.querySelector("#pb").value, name: box.querySelector("#pn").value || "OSPF" } });
      const cols = r.rows.length ? Object.keys(r.rows[0]) : [];
      out.innerHTML = `<div class="faint" style="font-size:12px;margin-bottom:8px">${r.rows.length} ligne(s) · ${r.ms} ms</div>` + (r.rows.length ? `<div class="table-wrap" style="max-height:420px"><table class="t"><tr>${cols.map((c) => `<th>${esc(c)}</th>`).join("")}</tr>
        ${r.rows.map((row) => `<tr>${cols.map((c) => `<td class="${typeof row[c] === "number" ? "num" : ""}">${esc(Array.isArray(row[c]) ? row[c].join(", ") : typeof row[c] === "number" ? (Number.isInteger(row[c]) ? row[c] : row[c].toFixed(3)) : row[c])}</td>`).join("")}</tr>`).join("")}</table></div>` : empty("Aucun résultat", ""));
    } catch (e) { out.innerHTML = `<div class="refusal">${esc(e.message)}</div>`; }
  };
  const status = async (force = false) => {
    const s = await api.get(`/api/neo4j/status${force ? "?force=true" : ""}`);
    const sy = s.sync || {};
    const nodes = Object.entries(s.nodes || {}).sort((a, b) => b[1] - a[1]), rels = Object.entries(s.relationships || {}).sort((a, b) => b[1] - a[1]);
    box.querySelector("#n-status").innerHTML = `<div class="card-h"><h3>Neo4j</h3><span class="badge ${s.connected ? "good" : s.configured ? "bad" : "warn"}">${s.connected ? "connecté" : s.configured ? "injoignable" : "non configuré"}</span></div>
      ${s.configured ? `<div class="faint mono" style="font-size:12px;margin-bottom:10px">${esc(s.uri_host || "")} · base ${esc(s.database || "neo4j")}</div>` : `<p class="muted" style="font-size:13px">Ajoutez NEO4J_URI, NEO4J_USERNAME et NEO4J_PASSWORD dans le fichier <span class="mono">.env</span> (Neo4j AuraDB Free convient), puis relancez. Le graphe NetworkX local fonctionne sans Neo4j.</p>`}
      ${!s.connected && s.detail ? `<div class="faint" style="font-size:12px">${esc(s.detail)}</div>` : ""}
      ${nodes.length ? `<div class="grid g2" style="gap:10px;margin-top:6px"><div><div class="section-t" style="margin-top:0">Nœuds</div>${nodes.map(([k, v]) => `<div class="row" style="font-size:12.5px;padding:2px 0"><span style="flex:1">${esc(k)}</span><b class="mono">${fmt.n(v)}</b></div>`).join("")}</div>
        <div><div class="section-t" style="margin-top:0">Relations</div>${rels.map(([k, v]) => `<div class="row" style="font-size:12.5px;padding:2px 0"><span style="flex:1">${esc(k)}</span><b class="mono">${fmt.n(v)}</b></div>`).join("")}</div></div>` : ""}
      <div class="row" style="margin-top:14px"><span class="chip"><span class="dot ${sy.status === "PASS" ? "good" : sy.status === "RUNNING" ? "warn" : sy.status === "FAIL" ? "bad" : ""}"></span>Synchronisation : ${esc(sy.status || "—")}${sy.seconds ? ` · ${fmt.s(sy.seconds)}` : ""}</span>
      <span class="spacer"></span>${s.configured ? `<button class="btn sm" id="sync">${icon("refresh")} Synchroniser</button>` : ""}</div>
      ${sy.detail && sy.status !== "PASS" ? `<div class="faint" style="font-size:12px;margin-top:6px">${esc(sy.detail)}</div>` : ""}`;
    box.querySelector("#sync")?.addEventListener("click", async () => { await api.post("/api/neo4j/sync"); toast("Synchronisation Neo4j lancée"); status(true); });
    if (sy.status === "RUNNING" && !poll) poll = setInterval(() => status(true), 3000);
    if (sy.status !== "RUNNING" && poll) { clearInterval(poll); poll = null; }
  };
  status();
}
