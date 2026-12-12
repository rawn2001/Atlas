// Assistant façon NotebookLM : sources à gauche, conversation au centre, raisonnement des agents à droite.
import { api } from "../api.js";
import { AGENTS, domain, esc, fmt, icon, renderAnswer, toast } from "../ui.js";

export const full = true;
const ORDER = ["supervisor", "research", "rerank_qc", "knowledge_graph", "reasoning", "generate", "verify"];
const FORMATS = [["", "Format auto"], ["short", "Réponse courte"], ["detailed", "Détaillée"], ["teaching", "Pédagogique"],
  ["structured_list", "Liste structurée"], ["comparison_table", "Tableau comparatif"], ["summary", "Résumé"]];
const VERDICT = { verified: ["good", "Vérifiée"], partially_supported: ["warn", "Partiellement soutenue"], insufficient: ["bad", "Insuffisante"], no_claims: ["warn", "Aucune affirmation"] };
const INTENT = { factual: "question factuelle", definition: "définition", comparison: "comparaison", relationship: "relation entre concepts",
  multi_document: "multi-documents", summary: "résumé", procedural: "procédure", explanation: "explication" };

let S = null;

export async function render(el, [convId], ctx) {
  const docs = await ctx.getDocs();
  const pre = JSON.parse(sessionStorage.getItem("atlas.sources") || "null");
  sessionStorage.removeItem("atlas.sources");
  S = { conv: convId || null, sel: new Set(pre || docs.map((d) => d.document_id)), msgs: [], active: null, busy: false, docs, ctx };
  el.innerHTML = `
  <div class="chat">
    <aside class="chat-col">
      <div class="head">
        <div class="tabs"><button class="tab on" data-lt="src">Sources</button><button class="tab" data-lt="hist">Historique</button></div>
        <div id="src-tools" class="col" style="gap:8px">
          <div class="search" style="max-width:none">${icon("search")}<input class="input" id="src-q" placeholder="Filtrer les sources" style="height:36px"></div>
          <div class="row" style="font-size:12.5px"><span id="src-count" class="muted"></span><span class="spacer"></span>
            <a href="javascript:void 0" id="src-all">Tout</a><span class="faint">·</span><a href="javascript:void 0" id="src-none">Aucun</a></div>
        </div>
      </div>
      <div class="body" id="left"></div>
    </aside>
    <section class="conv">
      <div class="thread" id="thread"></div>
      <div class="composer">
        <div class="box">
          <textarea id="q" rows="1" placeholder="Posez une question sur vos documents…"></textarea>
          <select class="input" id="fmt" style="width:160px;height:36px">${FORMATS.map(([v, l]) => `<option value="${v}">${l}</option>`).join("")}</select>
          <button class="btn primary" id="send" style="height:38px">${icon("send")}</button>
        </div>
        <div class="scope" id="scope"></div>
      </div>
    </section>
    <aside class="chat-col"><div class="head"><div class="row"><h3 style="flex:1">Raisonnement</h3><span class="chip" id="r-status">en attente</span></div></div>
      <div class="body" id="right"></div></aside>
  </div>`;

  const left = el.querySelector("#left");
  el.querySelectorAll("[data-lt]").forEach((t) => t.onclick = () => {
    el.querySelectorAll("[data-lt]").forEach((x) => x.classList.toggle("on", x === t));
    el.querySelector("#src-tools").classList.toggle("hidden", t.dataset.lt !== "src");
    t.dataset.lt === "src" ? drawSources(left) : drawHistory(left);
  });
  el.querySelector("#src-q").oninput = () => drawSources(left);
  el.querySelector("#src-all").onclick = () => { docs.forEach((d) => S.sel.add(d.document_id)); drawSources(left); };
  el.querySelector("#src-none").onclick = () => { S.sel.clear(); drawSources(left); };
  drawSources(left);

  const q = el.querySelector("#q");
  q.oninput = () => { q.style.height = "auto"; q.style.height = Math.min(160, q.scrollHeight) + "px"; };
  q.onkeydown = (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } };
  el.querySelector("#send").onclick = send;
  const prefill = sessionStorage.getItem("atlas.prefill");
  if (prefill) { sessionStorage.removeItem("atlas.prefill"); q.value = prefill; setTimeout(send, 50); }

  if (S.conv) {
    const c = await api.get(`/api/conversations/${S.conv}`);
    for (let i = 0; i < c.messages.length; i++) {
      const m = c.messages[i];
      if (m.role === "user") S.msgs.push({ role: "user", text: m.content });
      else S.msgs.push({ role: "bot", res: { ...m.payload, answer: m.payload.answer || { text: m.content } } });
    }
    S.active = S.msgs.filter((m) => m.role === "bot").at(-1) || null;
  }
  drawThread(); drawRight();
}

function scopeText() {
  const n = S.sel.size, all = S.docs.length;
  if (n === all) return `${icon("layers")} Recherche dans <b>tous vos documents</b> (${all})`;
  if (n === 1) { const d = S.docs.find((x) => S.sel.has(x.document_id)); return `${icon("file")} Mode <b>document</b> : uniquement « ${esc(d?.title)} »`; }
  return `${icon("filter")} Recherche limitée à <b>${n} documents sélectionnés</b>`;
}

function drawSources(left) {
  const q = (document.querySelector("#src-q")?.value || "").toLowerCase();
  const groups = {};
  S.docs.filter((d) => !q || d.title.toLowerCase().includes(q)).forEach((d) => (groups[d.domain] ||= []).push(d));
  left.innerHTML = Object.entries(groups).map(([dm, list]) => `<div class="src-group"><b><span class="dot" style="background:${domain(dm).color}"></span>${esc(domain(dm).label)}</b>
    ${list.map((d) => `<label class="src"><input type="checkbox" data-id="${d.document_id}" ${S.sel.has(d.document_id) ? "checked" : ""}>
      <span class="t">${esc(d.title)}${d.mine ? ` <span class="badge mine">import</span>` : ""}<br><small class="faint">${d.file_type.toUpperCase()} · ${d.chunks} passages</small></span></label>`).join("")}</div>`).join("");
  left.querySelectorAll("input[data-id]").forEach((c) => c.onchange = () => { c.checked ? S.sel.add(c.dataset.id) : S.sel.delete(c.dataset.id); updateScope(); });
  updateScope();
}
function updateScope() {
  document.querySelector("#src-count").textContent = `${S.sel.size} / ${S.docs.length} sources`;
  const sc = document.querySelector("#scope"); sc.innerHTML = scopeText(); sc.querySelector("svg").style.cssText = "width:14px;height:14px";
}

async function drawHistory(left) {
  const convs = await api.get("/api/conversations");
  left.innerHTML = `<button class="btn sm" id="newc" style="width:100%;margin:4px 0 10px">${icon("plus")} Nouvelle conversation</button>` +
    (convs.length ? convs.map((c) => `<div class="list-item" data-c="${c.id}" style="${c.id === S.conv ? "background:var(--grad-soft)" : ""}">
      <div style="flex:1;min-width:0"><div style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-size:13px">${esc(c.title)}</div><small class="faint">${fmt.ago(c.updated_at)}</small></div>
      <button class="icon-btn" data-del="${c.id}" title="Supprimer" style="width:28px;height:28px">${icon("trash")}</button></div>`).join("") : `<p class="muted" style="padding:8px">Aucune conversation.</p>`);
  left.querySelector("#newc").onclick = () => S.ctx.navigate("#/chat");
  left.querySelectorAll("[data-c]").forEach((x) => x.onclick = (e) => { if (!e.target.closest("[data-del]")) S.ctx.navigate(`#/chat/${x.dataset.c}`); });
  left.querySelectorAll("[data-del]").forEach((x) => x.onclick = async () => { await api.del(`/api/conversations/${x.dataset.del}`); drawHistory(left); });
}

function drawThread() {
  const th = document.querySelector("#thread");
  if (!S.msgs.length) {
    th.innerHTML = `<div class="empty-chat fade-in"><div class="big">${icon("brain")}</div>
      <h2>Interrogez vos documents</h2><p class="muted">Chaque réponse cite le <b>document</b> et la <b>page ou diapositive</b>. Les agents vérifient chaque phrase ;
      si l'information n'est pas dans vos documents, l'assistant le dit au lieu d'inventer.</p>
      <div class="grid g2" style="margin-top:22px;text-align:left">${[
        ["What is grid computing?", "définition · tous les documents"], ["Quelle est la différence entre DDP et FSDP ?", "comparaison"],
        ["Quel est le lien entre NAT et PAT ?", "relation entre concepts"], ["Compare les avantages de CNN et RNN selon mes cours.", "hors corpus → refus attendu"]]
        .map(([q, h]) => `<button class="suggest" data-q="${esc(q)}"><span>${esc(q)}</span><small>${esc(h)}</small></button>`).join("")}</div></div>`;
    th.querySelectorAll("[data-q]").forEach((b) => b.onclick = () => { document.querySelector("#q").value = b.dataset.q; send(); });
    return;
  }
  th.innerHTML = S.msgs.map((m, i) => m.role === "user"
    ? `<div class="msg user"><div class="av">${icon("chat")}</div><div class="bubble">${esc(m.text)}</div></div>`
    : `<div class="msg bot" data-i="${i}"><div class="av">${icon("spark")}</div><div class="bubble">${m.pending ? pendingHtml(m) : botHtml(m.res, i)}</div></div>`).join("");
  th.querySelectorAll(".cite").forEach((c) => c.onclick = () => {
    const i = +c.closest(".msg").dataset.i; S.active = S.msgs[i]; drawRight(c.dataset.cite);
  });
  th.querySelectorAll("[data-show]").forEach((b) => b.onclick = () => { S.active = S.msgs[+b.dataset.show]; drawRight(); });
  th.scrollTop = th.scrollHeight;
    th.querySelectorAll(".msg.bot .answer").forEach(linkDocNames);
}

function pendingHtml(m) {
  const cur = m.live?.current;
  return `<div class="row muted"><span class="spinner"></span>${cur ? `<span><b>${esc(AGENTS[cur]?.name || cur)}</b> — ${esc(AGENTS[cur]?.role || "")}</span>` : "En attente du GPU…"}</div>`;
}

function botHtml(res, i) {
  const a = res.answer || {};
  const v = res.verification || {};
  const [vc, vl] = VERDICT[v.verdict] || ["", ""];
  const body = a.refused
    ? `<div class="refusal"><div class="row" style="margin-bottom:6px">${icon("shield")}<b>Pas de réponse fiable dans vos documents</b></div>
       <div class="answer">${renderAnswer(a.text || "", res.citations || [])}</div>${a.refusal_reason ? `<div class="faint" style="font-size:12.5px;margin-top:6px">Raison : ${esc(a.refusal_reason)}</div>` : ""}</div>`
    : `<div class="answer">${renderAnswer(a.text || "", res.citations || [])}</div>`;
  const docsCited = [...new Map((res.citations || []).map((c) => [c.document_id, c])).values()];
  return `${body}
    ${docsCited.length && !a.refused ? `<div class="row wrap" style="gap:6px;margin-top:10px"><span class="faint" style="font-size:12px">Ouvrir :</span>${docsCited.map((c) => `<a class="chip clickable doc-chip" href="${docHref(c)}" title="Ouvrir ${esc(c.document_title)} à cet endroit">${icon("file")}${esc(c.document_title)} · ${esc(c.location || "")}</a>`).join("")}</div>` : ""}
    <div class="answer-meta">
      ${vl ? `<span class="badge ${vc}">${icon(vc === "good" ? "check" : "shield")} ${vl}${v.supported_ratio != null ? ` · ${Math.round(v.supported_ratio * 100)} %` : ""}</span>` : ""}
      ${a.is_fallback ? `<span class="badge warn">mode extractif (sans LLM)</span>` : ""}
      ${res.plan?.intent ? `<span class="chip">${esc(INTENT[res.plan.intent] || res.plan.intent)}</span>` : ""}
      ${res.seconds ? `<span class="chip">${icon("clock")} ${fmt.s(res.seconds)}</span>` : ""}
      <button class="chip clickable" data-show="${i}">${icon("brain")} Raisonnement & sources</button>
    </div>`;
}

function drawRight(focusKey) {
  const R = document.querySelector("#right");
  const st = document.querySelector("#r-status");
  const m = S.active;
  if (!m) { st.textContent = "en attente"; R.innerHTML = `<p class="muted" style="padding:8px">Le travail de chaque agent apparaîtra ici en direct : recherche, reranking, graphe, rédaction, vérification.</p>${agentsLegend()}`; return; }
  const res = m.res || {};
  const trace = m.pending ? m.live.trace : (res.trace || []);
  const byNode = Object.fromEntries(trace.map((t) => [t.node, t]));
  const nodes = [...ORDER]; if (byNode.refuse) nodes.push("refuse");
  st.innerHTML = m.pending ? `<span class="spinner" style="width:12px;height:12px"></span> en cours` : `${fmt.s(res.seconds)}`;
  const tl = nodes.map((n) => {
    const t = byNode[n]; const running = m.pending && m.live.current === n;
    const cls = running ? "running" : t ? t.status : (m.pending ? "" : "skipped");
    return `<div class="tl ${cls}"><div class="ic">${running ? '<span class="spinner" style="width:13px;height:13px"></span>' : icon(AGENTS[n].ic)}</div>
      <div><b>${AGENTS[n].name}</b><small>${esc(t?.summary || (running ? AGENTS[n].role : !t && !m.pending ? "non exécuté" : AGENTS[n].role))}</small></div>
      <span class="tm">${t ? fmt.s(t.seconds) : ""}</span></div>`;
  }).join("");
  let html = `<div class="section-t">${icon("layers")} Agents (${res.backend?.engine || "LangGraph"})</div><div class="timeline">${tl}</div>`;
  if (!m.pending) {
    const ooc = res.ooc || {};
    if (ooc.p_in_corpus != null) html += `<div class="section-t">${icon("filter")} Détection hors corpus</div>
      <div class="card flat" style="padding:12px"><div class="row" style="font-size:13px;margin-bottom:10px"><span>Probabilité « dans vos documents »</span><span class="spacer"></span><b class="mono">${Math.round(ooc.p_in_corpus * 100)} %</b></div>
      <div class="gauge"><i style="left:calc(${ooc.p_in_corpus * 100}% - 2px)"></i></div>
      <div class="faint" style="font-size:12px;margin-top:8px">${ooc.out_of_corpus ? "→ hors corpus : refus contrôlé" : "→ dans le corpus : réponse autorisée"}${ooc.calibrated ? " · détecteur calibré" : ""}</div></div>`;
    const cits = res.citations || [];
    html += `<div class="section-t">${icon("book")} Sources citées (${cits.length})</div>` + (cits.length ? cits.map((c) => `
      <div class="cit-card ${c.key === focusKey ? "flash open" : ""}" data-k="${c.key}">
        <header><span class="cite">${c.key.slice(1)}</span><b style="font-size:13px;flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(c.document_title || c.document_name)}</b>
        <span class="chip" style="height:22px;font-size:11.5px">${esc(c.location || "")}</span></header>
        <div class="row" style="gap:6px;margin-bottom:6px"><span class="dot" style="background:${domain(c.domain).color}"></span><span class="faint" style="font-size:12px">${esc(domain(c.domain).label)}</span>
        ${(c.extraction_methods || []).includes("ocr") ? `<span class="badge ocr">${esc(c.ocr_model || "OCR")}</span>` : ""}<span class="faint mono" style="font-size:11px">${esc(c.chunk_id)}</span></div>
        <p>${esc(c.excerpt_full || c.excerpt)}</p>
        <div class="row" style="margin-top:8px"><a href="${docHref(c)}" class="chip clickable">${icon("eye")} Ouvrir ${esc(c.location || "le document")}</a></div>
      </div>`).join("") : `<p class="muted" style="font-size:13px">Aucune source citée.</p>`);
    const claims = res.verification?.claims || [];
    if (claims.length) html += `<div class="section-t">${icon("shield")} Vérification phrase par phrase</div>` + claims.slice(0, 12).map((c) =>
      `<div class="row" style="align-items:flex-start;gap:8px;padding:6px 2px;font-size:12.5px"><span class="dot ${c.status === "supported" ? "good" : c.status === "partial" ? "warn" : "bad"}" style="margin-top:6px"></span>
       <span style="flex:1">${esc(c.claim.slice(0, 180))}${c.claim.length > 180 ? "…" : ""} <span class="faint">${(c.cited || []).join(" ")} · ${esc(c.method)}</span></span></div>`).join("");
  }
  R.innerHTML = html;
  R.querySelectorAll(".cit-card").forEach((c) => c.onclick = (e) => { if (!e.target.closest("a")) c.classList.toggle("open"); });
  if (focusKey) R.querySelector(`.cit-card[data-k="${focusKey}"]`)?.scrollIntoView({ behavior: "smooth", block: "center" });
}

function agentsLegend() {
  return `<div class="section-t">Les agents</div>` + [...ORDER, "refuse"].map((n) => `<div class="tl"><div class="ic">${icon(AGENTS[n].ic)}</div><div><b>${AGENTS[n].name}</b><small>${AGENTS[n].role}</small></div><span></span></div>`).join("");
}

async function send() {
  const q = document.querySelector("#q");
  const text = q.value.trim();
  if (!text || S.busy) return;
  if (!S.sel.size) { toast("Sélectionnez au moins une source", "err"); return; }
  S.busy = true; document.querySelector("#send").disabled = true;
  q.value = ""; q.style.height = "auto";
  S.msgs.push({ role: "user", text });
  const m = { role: "bot", pending: true, live: { trace: [], current: null }, res: {} };
  S.msgs.push(m); S.active = m;
  drawThread(); drawRight();
  const all = S.sel.size === S.docs.length;
  try {
    await api.stream("/api/chat/stream", { question: text, document_ids: all ? null : [...S.sel], conversation_id: S.conv, format: document.querySelector("#fmt").value || null }, (ev) => {
      if (ev.event === "queued") { S.conv = ev.conversation_id; history.replaceState(null, "", `#/chat/${S.conv}`); }
      else if (ev.event === "node_start") { m.live.current = ev.node; }
      else if (ev.event === "node_end") { m.live.trace.push(ev); m.live.current = null; }
      else if (ev.event === "final") { m.pending = false; m.res = ev.result; }
      else if (ev.event === "error") { m.pending = false; m.res = { answer: { text: `Erreur : ${ev.error}`, refused: true } }; }
      drawThread(); drawRight();
    });
  } catch (e) {
    m.pending = false; m.res = { answer: { text: e.message, refused: true } }; drawThread(); drawRight();
  }
  S.busy = false; document.querySelector("#send").disabled = false;
}

// ---------------------------------------------------------------------------------------- liens vers les documents
function docHref(c) {
  return `#/document/${encodeURIComponent(c.document_id)}${c.unit ? "/" + encodeURIComponent(c.unit) : ""}`;
}

// minuscules sans accents, même longueur que le texte d'origine
const norm = (t) => [...(t || "")].map((ch) => { const b = ch.normalize("NFD")[0].toLowerCase(); return b.length === ch.length ? b : ch; }).join("");

// Rend cliquable chaque nom de document écrit dans une réponse
function linkDocNames(box) {
  if (!S?.docs?.length) return;
  const names = [];
  for (const d of S.docs) {
    const base = (d.file_name || "").replace(/\.[a-z0-9]{2,5}$/i, "");
    for (const n of new Set([d.title, d.file_name, base])) if (n && n.trim().length >= 4) names.push([n.trim(), d.document_id]);
  }
  names.sort((a, b) => b[0].length - a[0].length);
  const walker = document.createTreeWalker(box, NodeFilter.SHOW_TEXT, {
    acceptNode: (n) => n.parentElement.closest("a,code,pre,.cite") ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT,
  });
  const nodes = []; while (walker.nextNode()) nodes.push(walker.currentNode);
  for (const node of nodes) {
    const text = node.nodeValue, low = norm(text);
    const hits = [];
    for (const [name, id] of names) {
      const k = norm(name); let from = 0, at;
      while ((at = low.indexOf(k, from)) >= 0) {
        const end = at + k.length;
        if (!hits.some((h) => at < h.end && end > h.start)) hits.push({ start: at, end, id });
        from = end;
      }
    }
    if (!hits.length) continue;
    hits.sort((a, b) => a.start - b.start);
    const frag = document.createDocumentFragment(); let pos = 0;
    for (const h of hits) {
      frag.append(text.slice(pos, h.start));
      const a = document.createElement("a");
      a.className = "doc-link"; a.href = `#/document/${encodeURIComponent(h.id)}`; a.title = "Ouvrir ce document";
      a.textContent = text.slice(h.start, h.end);
      frag.append(a); pos = h.end;
    }
    frag.append(text.slice(pos));
    node.replaceWith(frag);
  }
}