import { docLocation, domain, empty, esc, fmt, icon, typeBadge } from "../ui.js";

let filt = { q: "", domain: "all", type: "all" };

export async function render(el, _p, ctx) {
  const docs = await ctx.getDocs(true);
  const doms = [...new Set(docs.map((d) => d.domain))];
  el.innerHTML = `
    <div class="toolbar">
      <div class="search">${icon("search")}<input class="input" id="q" placeholder="Rechercher un document…" value="${esc(filt.q)}"></div>
      <div class="row wrap" id="doms">
        <span class="chip clickable ${filt.domain === "all" ? "on" : ""}" data-d="all">Tous · ${docs.length}</span>
        ${doms.map((d) => `<span class="chip clickable ${filt.domain === d ? "on" : ""}" data-d="${esc(d)}"><span class="dot" style="background:${domain(d).color}"></span>${esc(domain(d).label)} · ${docs.filter((x) => x.domain === d).length}</span>`).join("")}
      </div>
      <span class="spacer"></span>
      <select class="input" id="type" style="width:150px"><option value="all">Tous formats</option><option value="pdf">PDF</option><option value="pptx">PPTX</option><option value="docx">DOCX</option></select>
      <a class="btn primary" href="#/upload">${icon("plus")} Ajouter</a>
    </div>
    <div id="grid" class="doc-grid"></div>`;
  el.querySelector("#type").value = filt.type;
  const draw = () => {
    const q = filt.q.toLowerCase();
    const list = docs.filter((d) => (filt.domain === "all" || d.domain === filt.domain) && (filt.type === "all" || d.file_type === filt.type)
      && (!q || `${d.title} ${d.file_name} ${d.document_id}`.toLowerCase().includes(q)));
    el.querySelector("#grid").innerHTML = list.length ? list.map(card).join("") : empty("Aucun document", "Modifiez les filtres ou importez un fichier.", "search");
    el.querySelectorAll("[data-doc]").forEach((c) => c.onclick = () => ctx.navigate(`#/document/${c.dataset.doc}`));
  };
  el.querySelector("#q").oninput = (e) => { filt.q = e.target.value; draw(); };
  el.querySelector("#type").onchange = (e) => { filt.type = e.target.value; draw(); };
  el.querySelectorAll("[data-d]").forEach((c) => c.onclick = () => {
    filt.domain = c.dataset.d; el.querySelectorAll("[data-d]").forEach((x) => x.classList.toggle("on", x === c)); draw();
  });
  draw();
}

function card(d) {
  const dm = domain(d.domain);
  return `<div class="card doc-card fade-in" data-doc="${d.document_id}">
    <span class="stripe" style="background:${dm.color}"></span>
    <div class="row" style="gap:6px">${typeBadge(d.file_type)}${d.ocr_chunks ? `<span class="badge ocr">OCR</span>` : ""}${d.mine ? `<span class="badge mine">Mon import</span>` : ""}
      <span class="spacer"></span><span class="faint mono" style="font-size:11.5px">${d.document_id}</span></div>
    <h4>${esc(d.title)}</h4>
    <div class="row" style="gap:8px;font-size:12.5px"><span class="dot" style="background:${dm.color}"></span><span class="muted">${esc(dm.label)}</span>
      <span class="faint">·</span><span class="muted">${esc((d.language_main || "").toUpperCase())}</span></div>
    <div class="meta"><span><b>${esc(docLocation(d))}</b></span><span><b>${fmt.n(d.chunks)}</b> passages</span>${d.ocr_chunks ? `<span><b>${d.ocr_chunks}</b> avec OCR</span>` : ""}</div>
  </div>`;
}
