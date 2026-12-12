import { api } from "../api.js";
import { conceptNetwork } from "../graphviz.js";
import { docLocation, domain, empty, esc, fmt, icon, renderAnswer, toast, typeBadge } from "../ui.js";

let net = null;
export function unmount() { if (net) { net.destroy(); net = null; } }

export async function render(el, [docId, unitKey], ctx) {
  const d = await api.get(`/api/documents/${encodeURIComponent(docId)}`);
  ctx.setTitle(d.title);
  const dm = domain(d.domain);
  const unitLabel = (u) => (u.kind === "slide" ? `Diapositive ${u.number}` : u.kind === "page" ? `Page ${u.number}` : `Section ${u.number}`);
  el.innerHTML = `
  <div class="card">
    <div class="doc-head">
      <div class="doc-icon" style="background:color-mix(in srgb, ${dm.color} 20%, transparent);color:${dm.color}">${esc((d.file_type || "").toUpperCase())}</div>
      <div style="flex:1;min-width:0">
        <div class="row wrap" style="gap:6px;margin-bottom:6px">${typeBadge(d.file_type)}${d.ocr_chunks ? `<span class="badge ocr">${esc(d.ocr_engine || "OCR")}</span>` : ""}${d.mine ? `<span class="badge mine">Mon import</span>` : `<span class="badge">Corpus Kaggle</span>`}<span class="faint mono" style="font-size:12px">${d.document_id}</span></div>
        <h2 style="font-size:22px">${esc(d.title)}</h2>
        <div class="row wrap faint" style="gap:16px;margin-top:6px;font-size:13px">
          <span><span class="dot" style="background:${dm.color}"></span> ${esc(dm.label)}</span><span>${esc(docLocation(d))}</span>
          <span>${d.chunks} passages</span>${d.ocr_chunks ? `<span>${d.ocr_chunks} passages avec texte OCR</span>` : ""}
          <span>Langues : ${Object.entries(d.languages).map(([k, v]) => `${k} (${v})`).join(", ")}</span></div>
      </div>
      <div class="col" style="gap:8px">
        <button class="btn primary" id="ask">${icon("chat")} Discuter avec ce document</button>
        <button class="btn" id="quiz">${icon("studio")} Quiz & flashcards</button>
        ${d.mine ? `<button class="btn danger sm" id="del">${icon("trash")} Supprimer</button>` : ""}
      </div>
    </div>
  </div>
  <div class="tabs" style="max-width:720px">
    <button class="tab on" data-t="overview">Aperçu</button><button class="tab" data-t="units">${d.units[0]?.kind === "slide" ? "Diapo par diapo" : "Page par page"} · tuteur</button>
    <button class="tab" data-t="ocr">OCR & tableaux</button><button class="tab" data-t="map">Carte conceptuelle</button>
  </div>
  <div id="tab"></div>`;

  el.querySelector("#ask").onclick = () => { sessionStorage.setItem("atlas.sources", JSON.stringify([d.document_id])); ctx.navigate("#/chat"); };
  el.querySelector("#quiz").onclick = () => { sessionStorage.setItem("atlas.studio", JSON.stringify([d.document_id])); ctx.navigate("#/studio"); };
  el.querySelector("#del")?.addEventListener("click", async () => {
    if (!confirm(`Supprimer « ${d.title} » de votre base (index, graphe, Neo4j) ?`)) return;
    await api.del(`/api/documents/${d.document_id}`); toast("Document supprimé", "ok"); ctx.getDocs(true); ctx.navigate("#/library");
  });
  const tabs = { overview, units, ocr, map };
  el.querySelectorAll(".tab").forEach((t) => t.onclick = () => {
    el.querySelectorAll(".tab").forEach((x) => x.classList.toggle("on", x === t));
    unmount(); tabs[t.dataset.t](el.querySelector("#tab"));
  });
    const target = unitKey ? d.units.findIndex((u) => `${u.kind}-${u.number}` === unitKey) : -1;
  if (target >= 0) {
    el.querySelectorAll(".tab").forEach((x) => x.classList.toggle("on", x.dataset.t === "units"));
    units(el.querySelector("#tab"), target);
  } else overview(el.querySelector("#tab"));

  function overview(box) {
    const sents = d.summary.parts[0]?.sentences || [];
    box.innerHTML = `<div class="grid" style="grid-template-columns:1.5fr 1fr">
      <div class="card"><div class="card-h"><h3>Points clés du document</h3><span class="chip">TextRank extractif · cité</span></div>
        ${sents.length ? `<ol style="padding-left:20px;margin:0" class="col">${sents.map((s) => `<li style="line-height:1.6">${esc(s.text)} <span class="chip" style="height:22px;font-size:11.5px">${esc(s.source.location)}</span></li>`).join("")}</ol>` : `<p class="muted">Aucune phrase exploitable.</p>`}
      </div>
      <div class="card"><div class="card-h"><h3>Documents liés</h3><span class="chip">${icon("graph")} graphe</span></div>
        ${d.related.length ? d.related.map((r) => `<div class="list-item" data-rel="${r.document_id}" style="align-items:flex-start">
          <div style="flex:1;min-width:0"><b style="font-size:13.5px">${esc(r.title)}</b>
          <div class="faint" style="font-size:12px;margin-top:3px">${r.shared_concepts} concepts communs : ${esc(r.examples.slice(0, 5).join(", "))}</div></div></div>`).join("") : `<p class="muted">Aucun lien fort détecté.</p>`}
      </div></div>`;
    box.querySelectorAll("[data-rel]").forEach((x) => x.onclick = () => ctx.navigate(`#/document/${x.dataset.rel}`));
  }

    function units(box, start = 0) {
    box.innerHTML = `<div class="split">
      <div class="card" style="padding:10px"><div class="unit-list">${d.units.map((u, i) => `<div class="unit ${i === start ? "on" : ""}" data-i="${i}"><b>${unitLabel(u)}${u.title ? ` · ${esc(u.title.slice(0, 40))}` : ""}</b><span>${esc(u.preview)}</span></div>`).join("")}</div></div>
      <div class="col" id="unit-body"></div></div>`;
    const show = (i) => {
      const u = d.units[i];
      const cs = d.chunk_list.filter((c) => u.chunk_ids.includes(c.chunk_id));
      box.querySelector("#unit-body").innerHTML = `
        <div class="card"><div class="card-h"><h3>${unitLabel(u)}</h3>
          <button class="btn primary sm" id="explain">${icon("tutor")} Expliquer avec le tuteur IA</button></div>
          <div id="tutor"></div>
          <div class="col">${cs.map((c) => `<div class="chunk"><header><span class="badge">${esc(c.content_type)}</span>${(c.methods || []).includes("ocr") ? `<span class="badge ocr">OCR</span>` : ""}
            <span class="faint mono" style="font-size:11.5px">${c.chunk_id}</span><span class="spacer"></span><span class="faint" style="font-size:12px">${c.tokens || ""} tokens</span></header>${esc(c.text)}</div>`).join("")}</div></div>`;
      box.querySelector("#explain").onclick = async (e) => {
        const b = e.currentTarget; b.disabled = true;
        const t = box.querySelector("#tutor");
        t.innerHTML = `<div class="tutor row" style="margin-bottom:14px"><span class="spinner"></span> Le tuteur lit ${unitLabel(u).toLowerCase()} et prépare une explication…</div>`;
        try {
          const r = await api.post(`/api/documents/${d.document_id}/explain`, { kind: u.kind, number: u.number, language: d.language_main === "en" ? "en" : "fr" });
          t.innerHTML = `<div class="tutor fade-in" style="margin-bottom:14px"><div class="row" style="margin-bottom:8px">${icon("tutor")}<b>Explication du tuteur</b><span class="spacer"></span>
            <span class="chip">${esc(r.backend)} · ${fmt.s(r.seconds)}</span>${r.is_fallback ? `<span class="badge warn">extractif</span>` : ""}</div>
            <div class="answer">${renderAnswer(r.text, r.sources.map((s) => ({ key: s.key })))}</div>
            <div class="faint" style="font-size:12px;margin-top:8px">Sources : ${r.sources.map((s) => `${s.key} = ${esc(s.location)}`).join(" · ")}</div></div>`;
        } catch (err) { t.innerHTML = `<div class="refusal" style="margin-bottom:14px">${esc(err.message)}</div>`; }
        b.disabled = false;
      };
    };
    box.querySelectorAll(".unit").forEach((x) => x.onclick = () => { box.querySelectorAll(".unit").forEach((y) => y.classList.toggle("on", y === x)); show(+x.dataset.i); });
        if (d.units.length) {
      show(start);
      if (start) {
        box.querySelector(`.unit[data-i="${start}"]`)?.scrollIntoView({ block: "center" });
        box.querySelector("#unit-body .card")?.classList.add("flash");
      }
    }
  }

  function ocr(box) {
    const k = d.kaggle || { tables: [], ocr: [] };
    const ok = k.ocr.filter((o) => o.text);
    box.innerHTML = `<div class="grid g2">
      <div class="card"><div class="card-h"><h3>Texte reconnu par OCR</h3><span class="chip">${k.ocr.length ? `${esc(k.ocr[0].model || "")} · ${ok.length}/${k.ocr.length} non vides` : "—"}</span></div>
        ${ok.length ? `<div class="col" style="max-height:620px;overflow:auto">${ok.slice(0, 40).map((o) => `<div class="chunk"><header><span class="badge ocr">${o.slide ? `diapo ${o.slide}` : o.page ? `p. ${o.page}` : "image"}</span>
          <span class="faint mono" style="font-size:11.5px">${o.ocr_id}</span><span class="spacer"></span><span class="faint" style="font-size:12px">${o.seconds ? fmt.s(o.seconds) + " GPU" : ""}</span></header>${esc(o.text)}</div>`).join("")}</div>`
        : `<p class="muted">${d.mine ? "Résultats OCR intégrés directement aux passages (voir l'onglet page par page)." : "Aucun texte OCR pour ce document (texte natif suffisant)."}</p>`}</div>
      <div class="card"><div class="card-h"><h3>Tableaux extraits</h3><span class="chip">${k.tables.length}</span></div>
        ${k.tables.length ? k.tables.slice(0, 12).map((t) => `<div style="margin-bottom:14px"><div class="row" style="margin-bottom:6px;font-size:12.5px"><span class="badge">${esc(t.method)}</span>
          <span class="faint">${t.slide ? `diapo ${t.slide}` : t.page ? `page ${t.page}` : ""}</span></div><div class="table-wrap"><table class="t">${t.rows.map((r, i) =>
          `<tr>${r.map((c) => i ? `<td>${esc(c)}</td>` : `<th>${esc(c)}</th>`).join("")}</tr>`).join("")}</table></div></div>`).join("") : `<p class="muted">Aucun tableau.</p>`}</div></div>`;
  }

  async function map(box) {
    box.innerHTML = `<div class="graph-wrap"><div class="net" id="cmap"></div>
      <div class="legend"><span class="chip"><span class="dot" style="background:#8b7bff"></span>Document</span><span class="chip"><span class="dot" style="background:#33d1f0"></span>Concept</span>
      <span class="chip"><span class="dot" style="background:#ffc46b"></span>Entité</span><span class="chip">--- co-occurrence (NPMI)</span></div></div>`;
    const g = await api.get(`/api/graph/document/${d.document_id}`);
    if (!g.nodes.length) { box.innerHTML = empty("Pas de concept", "Graphe vide pour ce document"); return; }
    net = conceptNetwork(box.querySelector("#cmap"), g, { onNode: (n) => { if (n.shape !== "box") { sessionStorage.setItem("atlas.concept", n.label.replace(/\n/g, " ")); ctx.navigate("#/graph/concepts"); } } });
  }
}
