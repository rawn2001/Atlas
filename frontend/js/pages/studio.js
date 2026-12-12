// Studio d'apprentissage : quiz (extractif ou rédigé par le LLM), flashcards, fiche de révision exportable, comparaison.
import { api } from "../api.js";
import { confetti, domain, empty, esc, fmt, icon, renderMd, toast } from "../ui.js";

let S = null;

export async function render(el, _p, ctx) {
  const docs = await ctx.getDocs();
  const pre = JSON.parse(sessionStorage.getItem("atlas.studio") || "null"); sessionStorage.removeItem("atlas.studio");
  S = { docs, sel: new Set(pre || [docs.find((d) => d.document_id === "doc_017")?.document_id || docs[0].document_id]), tab: "quiz" };
  el.innerHTML = `
  <div class="card">
    <div class="card-h"><h3>Documents de révision</h3><span class="chip" id="selc"></span><span class="spacer"></span>
      <select class="input" id="add" style="width:340px"><option value="">+ Ajouter un document…</option>${docs.map((d) => `<option value="${d.document_id}">${esc(d.title)}</option>`).join("")}</select></div>
    <div class="row wrap" id="sel" style="gap:8px"></div>
  </div>
  <div class="tabs" style="max-width:640px">
    <button class="tab on" data-t="quiz">${icon("play")} Quiz</button><button class="tab" data-t="cards">${icon("card")} Flashcards</button>
    <button class="tab" data-t="guide">${icon("book")} Fiche de révision</button><button class="tab" data-t="compare">${icon("compare")} Comparer</button>
  </div>
  <div id="st"></div>`;
  const drawSel = () => {
    el.querySelector("#sel").innerHTML = [...S.sel].map((id) => { const d = docs.find((x) => x.document_id === id); return `<span class="chip on"><span class="dot" style="background:${domain(d?.domain).color}"></span>${esc(d?.title || id)}<a href="javascript:void 0" data-rm="${id}" style="color:var(--text-3)">✕</a></span>`; }).join("") || `<span class="muted">Aucun document sélectionné.</span>`;
    el.querySelector("#selc").textContent = `${S.sel.size} sélectionné(s)`;
    el.querySelectorAll("[data-rm]").forEach((x) => x.onclick = () => { S.sel.delete(x.dataset.rm); drawSel(); });
  };
  el.querySelector("#add").onchange = (e) => { if (e.target.value) S.sel.add(e.target.value); e.target.value = ""; drawSel(); };
  drawSel();
  const box = el.querySelector("#st");
  const tabs = { quiz, cards, guide, compare };
  el.querySelectorAll("[data-t]").forEach((t) => t.onclick = () => { el.querySelectorAll("[data-t]").forEach((x) => x.classList.toggle("on", x === t)); tabs[t.dataset.t](box); });
  quiz(box);
}

const ids = () => { if (!S.sel.size) { toast("Choisissez au moins un document", "err"); throw new Error("no docs"); } return [...S.sel]; };

// ----------------------------------------------------------------------------- quiz
function quiz(box) {
  box.innerHTML = `<div class="card"><div class="row wrap" style="gap:12px">
      <label class="field" style="width:260px">Générateur<select class="input" id="mode"><option value="llm">Rédigé par le LLM (Qwen) · cité</option><option value="extractive">Extractif (définitions des cours)</option></select></label>
      <label class="field" style="width:140px">Questions<select class="input" id="n"><option>5</option><option selected>8</option><option>10</option></select></label>
      <label class="field" style="width:160px">Difficulté<select class="input" id="diff"><option value="easy">Facile</option><option value="medium" selected>Moyenne</option><option value="hard">Difficile</option></select></label>
      <span class="spacer"></span><button class="btn primary" id="gen" style="margin-top:20px">${icon("spark")} Générer le quiz</button></div></div>
    <div id="qz"></div>`;
  box.querySelector("#gen").onclick = async () => {
    const out = box.querySelector("#qz");
    const mode = box.querySelector("#mode").value;
    out.innerHTML = `<div class="card row" style="justify-content:center;padding:40px"><span class="spinner"></span><span class="muted">${mode === "llm" ? "Le LLM lit les passages et rédige les questions (≈ 5-10 s par question)…" : "Extraction des définitions…"}</span></div>`;
    try {
      const r = await api.post("/api/studio/quiz", { document_ids: ids(), n: +box.querySelector("#n").value, mode, difficulty: box.querySelector("#diff").value, language: "fr" });
      if (!r.items?.length) { out.innerHTML = empty("Pas assez de matière", r.warning || "Aucune question valide n'a pu être générée pour ces documents."); return; }
      if (r.fallback_from_llm) toast(`LLM indisponible : quiz extractif (${r.fallback_from_llm})`, "err");
      play(out, r);
    } catch (e) { if (e.message !== "no docs") out.innerHTML = `<div class="refusal">${esc(e.message)}</div>`; }
  };
}

function play(out, r) {
  const items = r.items; let i = 0, score = 0; const res = [];
  const step = () => {
    if (i >= items.length) return finish();
    const it = items[i];
    const opts = it.options || null;
    out.innerHTML = `<div class="card quiz-card fade-in">
      <div class="row" style="margin-bottom:14px"><div class="progress-dots">${items.map((_, k) => `<i class="${k < i ? (res[k] ? "ok" : "ko") : k === i ? "cur" : ""}"></i>`).join("")}</div><span class="spacer"></span>
        <span class="chip">${i + 1} / ${items.length}</span><span class="chip">${r.mode === "llm" && !r.fallback_from_llm ? "LLM" : "extractif"}</span></div>
      <h3 style="font-size:18px;line-height:1.45;margin-bottom:18px">${esc(it.question)}</h3>
      <div class="col" style="gap:10px" id="opts">${opts ? opts.map((o, k) => `<button class="opt" data-o="${esc(o)}"><span class="k">${"ABCD"[k] || k + 1}</span><span>${esc(o)}</span></button>`).join("")
        : `<textarea class="input" rows="3" id="open" placeholder="Votre réponse…"></textarea><button class="btn" id="reveal">Voir la réponse de référence</button>`}</div>
      <div id="fb"></div></div>`;
    const feedback = (ok) => {
      res[i] = ok; if (ok) score++;
      out.querySelector("#fb").innerHTML = `<div class="tutor fade-in" style="margin-top:16px"><div class="row" style="margin-bottom:6px"><span class="badge ${ok ? "good" : "bad"}">${ok ? "Correct" : "Incorrect"}</span>
        <span class="faint" style="font-size:12.5px">Réponse : <b style="color:var(--text)">${esc(it.answer)}</b></span></div>
        ${it.explanation ? `<p style="margin:6px 0;font-size:13.5px">${esc(it.explanation)}</p>` : ""}
        <div class="faint" style="font-size:12px">Source : ${esc(it.source?.document_name || "")} · ${esc(it.source?.location || "")}</div>
        <div class="row" style="margin-top:12px"><span class="spacer"></span><button class="btn primary sm" id="next">${i + 1 < items.length ? "Question suivante →" : "Voir mon score"}</button></div></div>`;
      out.querySelector("#next").onclick = () => { i++; step(); };
    };
    if (opts) out.querySelectorAll(".opt").forEach((b) => b.onclick = () => {
      if (out.querySelector("#fb").innerHTML) return;
      const ok = b.dataset.o === it.answer;
      out.querySelectorAll(".opt").forEach((x) => { if (x.dataset.o === it.answer) x.classList.add("right"); });
      if (!ok) b.classList.add("wrong");
      feedback(ok);
    });
    else out.querySelector("#reveal").onclick = () => {
      out.querySelector("#fb").innerHTML = `<div class="tutor" style="margin-top:14px"><b>Réponse de référence :</b> ${esc(it.answer)}<div class="row" style="margin-top:12px"><span class="faint">Votre réponse était-elle juste ?</span><span class="spacer"></span>
        <button class="btn sm" id="ko">Non</button><button class="btn sm primary" id="ok">Oui</button></div></div>`;
      out.querySelector("#ok").onclick = () => feedback(true); out.querySelector("#ko").onclick = () => feedback(false);
    };
  };
  const finish = async () => {
    const p = score / items.length;
    out.innerHTML = `<div class="card quiz-card fade-in" style="text-align:center;padding:34px">
      <div class="score-ring" style="background:conic-gradient(var(--accent-2) ${p * 360}deg, var(--panel-3) 0)"><div>${score}/${items.length}</div></div>
      <h2 style="margin-top:18px">${p >= .8 ? "Excellent ! 🎉" : p >= .5 ? "Bien joué 👍" : "À retravailler 💪"}</h2>
      <p class="muted">${p >= .8 ? "Vous maîtrisez ce chapitre." : "Relisez les passages cités puis retentez le quiz."}</p>
      <div class="row" style="justify-content:center;margin-top:14px"><button class="btn primary" id="again">${icon("refresh")} Nouveau quiz</button></div></div>`;
    if (p >= .8) confetti();
    out.querySelector("#again").onclick = () => document.querySelector("#gen").click();
    try { await api.post("/api/studio/result", { kind: "quiz", score, total: items.length, document_ids: [...S.sel] }); } catch { /* non bloquant */ }
  };
  step();
}

// ----------------------------------------------------------------------------- flashcards
async function cards(box) {
  box.innerHTML = `<div class="card row" style="justify-content:center;padding:40px"><span class="spinner"></span><span class="muted">Création des cartes…</span></div>`;
  let r; try { r = await api.post("/api/studio/flashcards", { document_ids: ids(), n: 20 }); } catch (e) { box.innerHTML = e.message === "no docs" ? "" : `<div class="refusal">${esc(e.message)}</div>`; return; }
  if (!r.cards.length) { box.innerHTML = empty("Aucune carte", "Pas de définition ou de sigle exploitable dans ces documents."); return; }
  let i = 0; const known = new Set();
  const draw = () => {
    const c = r.cards[i];
    box.innerHTML = `<div class="col" style="align-items:center;gap:18px">
      <div class="row" style="width:100%;max-width:640px"><span class="chip">${i + 1} / ${r.cards.length}</span><span class="chip"><span class="dot good"></span>${known.size} maîtrisée(s)</span><span class="spacer"></span><span class="chip">${esc(c.difficulty)}</span></div>
      <div class="flip" id="fl"><div class="inner">
        <div class="face front"><span class="faint" style="font-size:12px;letter-spacing:.1em;text-transform:uppercase">Notion</span><h2 style="margin-top:10px">${esc(c.front)}</h2><span class="faint" style="margin-top:18px;font-size:12.5px">Cliquez pour retourner</span></div>
        <div class="face back"><p>${esc(c.back)}</p><span class="faint" style="font-size:12px;margin-top:14px">${esc(c.source.document_name)} · ${esc(c.source.location)}</span></div>
      </div></div>
      <div class="row"><button class="btn" id="prev">←</button><button class="btn" id="again">${icon("refresh")} À revoir</button><button class="btn primary" id="know">${icon("check")} Je sais</button><button class="btn" id="nxt">→</button></div></div>`;
    box.querySelector("#fl").onclick = (e) => e.currentTarget.classList.toggle("on");
    box.querySelector("#prev").onclick = () => { i = (i - 1 + r.cards.length) % r.cards.length; draw(); };
    box.querySelector("#nxt").onclick = () => { i = (i + 1) % r.cards.length; draw(); };
    box.querySelector("#again").onclick = () => { known.delete(i); i = (i + 1) % r.cards.length; draw(); };
    box.querySelector("#know").onclick = () => {
      known.add(i);
      if (known.size === r.cards.length) { confetti(); toast("Toutes les cartes sont maîtrisées !", "ok"); api.post("/api/studio/result", { kind: "flashcards", score: known.size, total: r.cards.length, document_ids: [...S.sel] }).catch(() => {}); }
      i = (i + 1) % r.cards.length; draw();
    };
  };
  draw();
}

// ----------------------------------------------------------------------------- fiche de révision
async function guide(box) {
  box.innerHTML = `<div class="card row" style="justify-content:center;padding:40px"><span class="spinner"></span><span class="muted">Rédaction de la fiche…</span></div>`;
  let g; try { g = await api.post("/api/studio/guide", { document_ids: ids() }); } catch (e) { box.innerHTML = e.message === "no docs" ? "" : `<div class="refusal">${esc(e.message)}</div>`; return; }
  box.innerHTML = `<div class="grid" style="grid-template-columns:1fr 300px;align-items:start">
    <div class="card md fade-in">${renderMd(g.markdown)}</div>
    <div class="col"><div class="card"><div class="card-h"><h3>Exporter</h3></div><div class="col" style="gap:8px">
      ${["pdf", "docx", "md"].map((f) => `<button class="btn" data-f="${f}">${icon("download")} ${f.toUpperCase()}</button>`).join("")}</div></div>
      <div class="card"><div class="card-h"><h3>Concepts clés</h3></div><div class="row wrap" style="gap:6px">${g.key_concepts.map((k) => `<span class="chip">${esc(k)}</span>`).join("")}</div></div></div></div>`;
  box.querySelectorAll("[data-f]").forEach((b) => b.onclick = async () => {
    b.disabled = true;
    try {
      const blob = await api.blob("/api/studio/export", { document_ids: [...S.sel], format: b.dataset.f });
      const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = `fiche_de_revision.${b.dataset.f}`; a.click();
    } catch (e) { toast(e.message, "err"); }
    b.disabled = false;
  });
}

// ----------------------------------------------------------------------------- comparaison
async function compare(box) {
  if (S.sel.size < 2) { box.innerHTML = empty("Sélectionnez au moins deux documents", "Ajoutez un second document avec le menu « Ajouter un document ».", "compare"); return; }
  box.innerHTML = `<div class="card row" style="justify-content:center;padding:40px"><span class="spinner"></span><span class="muted">Comparaison via le graphe…</span></div>`;
  const r = await api.post("/api/studio/compare", { document_ids: [...S.sel] });
  const t = (id) => S.docs.find((d) => d.document_id === id)?.title || id;
  box.innerHTML = `<div class="card fade-in"><div class="card-h"><h3>Concepts communs</h3><span class="chip">${r.common_concepts.length}</span></div>
      <div class="table-wrap"><table class="t"><tr><th>Concept</th>${r.document_ids.map((d) => `<th>${esc(t(d))}</th>`).join("")}</tr>
      ${r.comparison_table.map((row) => `<tr><td><b>${esc(row.concept)}</b></td>${r.document_ids.map((d) => `<td>${row[d] ? `${esc(row[d].text)}<div class="faint" style="font-size:11.5px;margin-top:4px">${esc(row[d].source.location)}</div>` : "—"}</td>`).join("")}</tr>`).join("")}</table></div></div>
    <div class="grid g${Math.min(3, r.document_ids.length)}" style="margin-top:16px">${r.document_ids.map((d) => `<div class="card"><div class="card-h"><h3 style="font-size:14px">Propre à « ${esc(t(d))} »</h3></div>
      <div class="row wrap" style="gap:6px">${(r.unique_concepts[d] || []).map((k) => `<span class="chip">${esc(k)}</span>`).join("") || '<span class="muted">—</span>'}</div></div>`).join("")}</div>`;
}
