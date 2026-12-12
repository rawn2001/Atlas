// Import d'un nouveau document : le fichier traverse TOUT le pipeline (M1 → M2 → embeddings → index → graphe → Neo4j).
import { api } from "../api.js";
import { esc, fmt, icon, toast } from "../ui.js";

let timer = null;
export function unmount() { clearInterval(timer); timer = null; }

export async function render(el, _p, ctx) {
  el.innerHTML = `
  <div class="grid" style="grid-template-columns:1.1fr .9fr;align-items:start">
    <div class="col" style="gap:16px">
      <label class="drop" id="drop">
        <input type="file" id="file" accept=".pdf,.docx,.pptx" hidden>
        <div class="big">${icon("upload")}</div>
        <h2>Déposez un document ici</h2>
        <p class="muted" style="margin:8px 0 14px">PDF, PowerPoint ou Word · il rejoint votre base personnelle (privé)</p>
        <span class="btn primary">${icon("plus")} Choisir un fichier</span>
      </label>
      <div class="card">
        <div class="card-h"><h3>Options</h3></div>
        <label class="field">OCR des pages et images sans texte
          <select class="input" id="ocr"><option value="light">OCR léger sur ce PC (RapidOCR / Tesseract)</option><option value="none">Désactivé (texte natif uniquement, plus rapide)</option></select></label>
        <p class="faint" style="font-size:12.5px;margin:10px 0 0">Le corpus d'origine a été traité sur Kaggle avec <b>DeepSeek-OCR</b> (≈ 7 Go de VRAM).
        Sur ce PC (4 Go), les nouveaux imports utilisent un OCR léger : les mêmes règles de routage décident quelles pages et images passent par l'OCR.</p>
      </div>
      <div class="card" id="jobs-card"><div class="card-h"><h3>Imports récents</h3></div><div id="jobs"></div></div>
    </div>
    <div class="card" id="pipeline-card">
      <div class="card-h"><h3>Pipeline de traitement</h3><span class="chip" id="job-status">en attente d'un fichier</span></div>
      <div id="pipeline">${stepper(defaultStages())}</div>
      <div id="result"></div>
    </div>
  </div>`;
  const drop = el.querySelector("#drop"), input = el.querySelector("#file");
  ["dragenter", "dragover"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (ev) => ev.dataTransfer.files[0] && start(ev.dataTransfer.files[0]));
  input.onchange = () => input.files[0] && start(input.files[0]);
  drawJobs();

  async function start(file) {
    if (!/\.(pdf|docx|pptx)$/i.test(file.name)) { toast("Formats acceptés : PDF, DOCX, PPTX", "err"); return; }
    const fd = new FormData(); fd.append("file", file); fd.append("ocr", el.querySelector("#ocr").value);
    el.querySelector("#result").innerHTML = "";
    el.querySelector("#job-status").innerHTML = `<span class="spinner" style="width:12px;height:12px"></span> envoi de ${esc(file.name)}…`;
    try {
      const job = await api.upload("/api/upload", fd);
      follow(job.job_id);
    } catch (e) { toast(e.message, "err"); el.querySelector("#job-status").textContent = "échec de l'envoi"; }
  }

  function follow(id) {
    unmount();
    const t0 = Date.now();
    let finished = false;
    const tick = async () => {
      if (finished) return;
      const j = await api.get(`/api/jobs/${id}`);
      if (finished) return;
      el.querySelector("#pipeline").innerHTML = stepper(j.stages);
      const label = { queued: "en file", waiting_gpu: "en attente du GPU", running: "traitement en cours", done: "terminé", duplicate: "déjà présent", failed: "échec" }[j.status] || j.status;
      el.querySelector("#job-status").innerHTML = `${["running", "queued", "waiting_gpu"].includes(j.status) ? '<span class="spinner" style="width:12px;height:12px"></span>' : `<span class="dot ${j.status === "done" ? "good" : j.status === "failed" ? "bad" : "warn"}"></span>`} ${esc(j.file_name)} · ${label} · ${Math.round((Date.now() - t0) / 1000)} s`;
      if (["done", "duplicate", "failed"].includes(j.status)) {
        finished = true; unmount(); showResult(j); ctx.getDocs(true); drawJobs();
        if (j.status === "done") toast(`« ${j.file_name} » est prêt à être interrogé`, "ok");
      }
    };
    tick(); timer = setInterval(tick, 900);
  }

  function showResult(j) {
    const r = j.result || {}, c = r.card || {};
    el.querySelector("#result").innerHTML = j.status === "failed"
      ? `<div class="refusal" style="margin-top:14px"><b>Échec :</b> ${esc(j.error || r.error)}</div>`
      : `<div class="tutor fade-in" style="margin-top:16px">
        <div class="row" style="margin-bottom:10px">${icon("check")}<b>${j.status === "duplicate" ? "Ce fichier est déjà dans la base" : "Document ajouté à votre base de connaissances"}</b></div>
        <div class="grid g3" style="gap:10px;margin-bottom:12px">
          <div><div class="faint" style="font-size:12px">Identifiant</div><b class="mono">${esc(r.document_id)}</b></div>
          <div><div class="faint" style="font-size:12px">Passages (chunks)</div><b>${fmt.n(r.chunks ?? c.chunks)}</b></div>
          <div><div class="faint" style="font-size:12px">Durée totale</div><b>${fmt.s(r.seconds)}</b></div>
        </div>
        ${(r.related_documents || []).length ? `<div class="faint" style="font-size:12.5px;margin-bottom:6px">Relié automatiquement dans le graphe à :</div>
          <div class="col" style="gap:6px;margin-bottom:12px">${r.related_documents.slice(0, 4).map((x) => `<div class="row" style="font-size:13px">${icon("graph")}<b>${esc(x.title)}</b><span class="faint">${x.shared_concepts} concepts communs · ${esc(x.examples.slice(0, 4).join(", "))}</span></div>`).join("")}</div>` : ""}
        <div class="row wrap"><button class="btn primary sm" id="go-ask">${icon("chat")} Interroger ce document</button>
          <a class="btn sm" href="#/document/${r.document_id}">${icon("eye")} Ouvrir</a><a class="btn sm" href="#/graph">${icon("graph")} Voir dans le graphe</a></div></div>`;
    el.querySelector("#go-ask")?.addEventListener("click", () => { sessionStorage.setItem("atlas.sources", JSON.stringify([r.document_id])); ctx.navigate("#/chat"); });
  }

  async function drawJobs() {
    const jobs = await api.get("/api/jobs");
    el.querySelector("#jobs").innerHTML = jobs.length ? jobs.slice(0, 8).map((j) => `<div class="list-item" data-j="${j.job_id}">
      <span class="dot ${j.status === "done" ? "good" : j.status === "failed" ? "bad" : "warn"}"></span>
      <div style="flex:1;min-width:0"><div style="font-size:13.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${esc(j.file_name)}</div>
      <small class="faint">${fmt.ago(j.created_at)} · ${esc(j.result?.document_id || j.status)}${j.result?.chunks ? ` · ${j.result.chunks} passages` : ""}</small></div></div>`).join("")
      : `<p class="muted">Aucun import pour l'instant.</p>`;
    el.querySelectorAll("[data-j]").forEach((x) => x.onclick = () => follow(x.dataset.j));
  }
}

function defaultStages() {
  return [["validation", "Validation du fichier"], ["extraction", "Extraction native (M1)"], ["ocr", "Routage + OCR"], ["chunking", "Nettoyage & chunking (M2)"],
    ["embedding", "Embeddings bge-m3 + index FAISS/BM25"], ["graph", "Knowledge graph & relations"], ["neo4j", "Synchronisation Neo4j"]]
    .map(([key, label]) => ({ key, label, status: "pending", detail: "" }));
}
function stepper(stages) {
  return `<div class="stepper">${stages.map((s, i) => `<div class="step ${s.status}"><div class="n">${s.status === "done" ? icon("check") : s.status === "failed" ? icon("x") : s.status === "running" ? '<span class="spinner" style="border-top-color:#fff"></span>' : i + 1}</div>
    <div><b>${esc(s.label)}</b><small>${esc(s.detail || (s.status === "pending" ? "en attente" : s.status === "skip" ? "non applicable" : ""))}</small></div>
    <span class="tm">${s.seconds != null ? fmt.s(s.seconds) : ""}</span></div>`).join("")}</div>`;
}
