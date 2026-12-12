// Utilitaires d'interface : échappement, icônes, toasts, rendu Markdown avec citations, couleurs de domaine.

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

export function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

export const fmt = {
  n: (x) => (x == null ? "—" : Number(x).toLocaleString("fr-FR")),
  pct: (x, d = 0) => (x == null ? "—" : `${(x * 100).toFixed(d)} %`),
  dec: (x, d = 2) => (x == null ? "—" : Number(x).toFixed(d).replace(".", ",")),
  s: (x) => (x == null ? "—" : x < 1 ? `${Math.round(x * 1000)} ms` : `${Number(x).toFixed(1).replace(".", ",")} s`),
  ago(ts) {
    if (!ts) return "";
    const d = (Date.now() / 1000 - ts);
    if (d < 60) return "à l'instant";
    if (d < 3600) return `il y a ${Math.floor(d / 60)} min`;
    if (d < 86400) return `il y a ${Math.floor(d / 3600)} h`;
    return new Date(ts * 1000).toLocaleDateString("fr-FR");
  },
};

const DOMAINS = {
  cloud: { label: "Cloud", color: "var(--d-cloud)", hex: "#5bb8ff" },
  deeplearning: { label: "Deep Learning", color: "var(--d-deeplearning)", hex: "#a78bfa" },
  ipnet: { label: "Réseaux IP", color: "var(--d-ipnet)", hex: "#3ddc97" },
  programmec: { label: "Programmation C", color: "var(--d-programmec)", hex: "#ffb547" },
  gestion_de_projet: { label: "Gestion de projet", color: "var(--d-gestion_de_projet)", hex: "#ff7eb6" },
  uploads: { label: "Mes imports", color: "var(--d-uploads)", hex: "#33d1f0" },
};
export const domain = (d) => DOMAINS[d] || { label: d || "Autre", color: "var(--text-3)", hex: "#8890b5" };
export const domains = DOMAINS;

export function docLocation(d) {
  if (d.pages) return `${d.pages} pages`;
  if (d.slides) return `${d.slides} diapos`;
  if (d.paragraphs) return `${d.paragraphs} paragraphes`;
  return "";
}

// ------------------------------------------------------------------ icônes (traits, 24×24)
const P = {
  home: '<path d="M3 10.5 12 3l9 7.5V20a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1z"/>',
  library: '<path d="M4 4h4v16H4zM10 4h4v16h-4z"/><path d="m16.5 4.6 3.9 1 -3.9 14.8-3.9-1z"/>',
  chat: '<path d="M21 12a8 8 0 0 1-11.6 7.1L4 20.5l1.4-4.9A8 8 0 1 1 21 12z"/><path d="M8.5 11h7M8.5 14h4"/>',
  upload: '<path d="M12 16V4M7 9l5-5 5 5"/><path d="M4 16v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"/>',
  graph: '<circle cx="6" cy="6" r="2.5"/><circle cx="18" cy="7" r="2.5"/><circle cx="12" cy="18" r="2.5"/><path d="M8.2 7.2l7.5.5M7.3 8.2l3.6 7.6M16.9 9.2l-3.8 6.8"/>',
  studio: '<path d="M12 3 3 8l9 5 9-5z"/><path d="M7 10.5V16c0 1.5 2.2 3 5 3s5-1.5 5-3v-5.5"/><path d="M21 8v6"/>',
  chart: '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
  cpu: '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
  logout: '<path d="M15 4h3a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2h-3M10 17l5-5-5-5M15 12H3"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
  moon: '<path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/>',
  search: '<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/>',
  send: '<path d="M22 2 11 13M22 2l-7 20-4-9-9-4z"/>',
  spark: '<path d="M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2.5 2.5M15.5 15.5 18 18M6 18l2.5-2.5M15.5 8.5 18 6"/>',
  brain: '<path d="M9 4a3 3 0 0 0-3 3 3 3 0 0 0-2 5 3 3 0 0 0 2 5 3 3 0 0 0 3 3h1V4z"/><path d="M15 4a3 3 0 0 1 3 3 3 3 0 0 1 2 5 3 3 0 0 1-2 5 3 3 0 0 1-3 3h-1V4z"/>',
  route: '<circle cx="6" cy="19" r="2"/><circle cx="18" cy="5" r="2"/><path d="M6 17V9a4 4 0 0 1 4-4h6M18 7v8a4 4 0 0 1-4 4H8"/>',
  filter: '<path d="M3 5h18l-7 8v6l-4 2v-8z"/>',
  layers: '<path d="m12 3 9 5-9 5-9-5z"/><path d="m3 13 9 5 9-5"/>',
  check: '<path d="m5 12 5 5 9-10"/>',
  x: '<path d="M6 6l12 12M18 6 6 18"/>',
  shield: '<path d="M12 3 4 6v6c0 5 3.5 8 8 9 4.5-1 8-4 8-9V6z"/><path d="m9 12 2 2 4-4"/>',
  book: '<path d="M4 4.5A2.5 2.5 0 0 1 6.5 2H20v17H6.5A2.5 2.5 0 0 0 4 21.5z"/><path d="M4 19.5V4.5M8 7h8M8 11h6"/>',
  file: '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/>',
  db: '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v6c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 11v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"/>',
  eye: '<path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
  trash: '<path d="M3 6h18M8 6V4h8v2M6 6l1 15h10l1-15"/>',
  download: '<path d="M12 4v12M7 11l5 5 5-5M4 20h16"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  refresh: '<path d="M21 12a9 9 0 1 1-2.6-6.4L21 8"/><path d="M21 3v5h-5"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  card: '<rect x="3" y="5" width="18" height="14" rx="2"/><path d="M7 10h10M7 14h6"/>',
  play: '<path d="M7 4v16l13-8z"/>',
  compare: '<path d="M8 3v18M16 3v18M3 8h5M16 16h5"/>',
  history: '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5M12 7v5l4 2"/>',
  chev: '<path d="m9 6 6 6-6 6"/>',
  tutor: '<path d="M3 7l9-4 9 4-9 4z"/><path d="M12 11v10M7 9.5V15c0 1 2 2.5 5 2.5"/>',
};
export const icon = (name, cls = "") =>
  `<svg class="i ${cls}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${P[name] || ""}</svg>`;

export const LOGO = `<div class="brand-mark" style="background:none;box-shadow:none"><img src="assets/atlas-robot.png" alt="Atlas" style="width:100%;height:100%;object-fit:contain"></div>`;

// ------------------------------------------------------------------ toasts
export function toast(msg, kind = "") {
  let box = $(".toasts");
  if (!box) { box = document.createElement("div"); box.className = "toasts"; document.body.appendChild(box); }
  const t = document.createElement("div");
  t.className = `toast ${kind}`;
  t.innerHTML = esc(msg);
  box.appendChild(t);
  setTimeout(() => { t.style.opacity = "0"; t.style.transition = ".3s"; setTimeout(() => t.remove(), 300); }, kind === "err" ? 6000 : 3500);
}

// ------------------------------------------------------------------ Markdown + citations [S1]
export function renderAnswer(text, citations = []) {
  const keys = new Set(citations.map((c) => c.key));
  let html = window.marked ? window.marked.parse(text || "", { breaks: true }) : esc(text).replace(/\n/g, "<br>");
  html = window.DOMPurify ? window.DOMPurify.sanitize(html) : html;
  return html.replace(/\[(S\d+)\]/g, (m, k) => `<span class="cite${keys.has(k) || !citations.length ? "" : " faint"}" data-cite="${k}" title="Voir la source ${k}">${k.slice(1)}</span>`);
}
export function renderMd(text) {
  const html = window.marked ? window.marked.parse(text || "") : esc(text);
  return window.DOMPurify ? window.DOMPurify.sanitize(html) : html;
}

export function typeBadge(t) {
  return `<span class="badge ${esc(t)}">${esc((t || "?").toUpperCase())}</span>`;
}

export function empty(title, sub = "", ic = "spark") {
  return `<div class="card flat" style="text-align:center;padding:40px 20px">
    <div style="width:46px;height:46px;border-radius:14px;margin:0 auto 12px;display:grid;place-items:center;background:var(--grad-soft);color:var(--accent-2)">${icon(ic)}</div>
    <h3>${esc(title)}</h3><p class="muted" style="margin:6px 0 0">${esc(sub)}</p></div>`;
}

export function confetti() {
  const c = document.createElement("canvas");
  c.className = "confetti"; c.width = innerWidth; c.height = innerHeight; document.body.appendChild(c);
  const ctx = c.getContext("2d");
  const cols = ["#8b7bff", "#33d1f0", "#ffc46b", "#3ddc97", "#ff7eb6"];
  const ps = Array.from({ length: 140 }, () => ({ x: innerWidth / 2, y: innerHeight / 3, vx: (Math.random() - .5) * 14, vy: Math.random() * -12 - 4, r: Math.random() * 6 + 3, c: cols[Math.floor(Math.random() * cols.length)], a: Math.random() * 6 }));
  let f = 0;
  (function tick() {
    ctx.clearRect(0, 0, c.width, c.height);
    ps.forEach((p) => { p.vy += .35; p.x += p.vx; p.y += p.vy; p.a += .1; ctx.save(); ctx.translate(p.x, p.y); ctx.rotate(p.a); ctx.fillStyle = p.c; ctx.fillRect(-p.r / 2, -p.r / 2, p.r, p.r * .6); ctx.restore(); });
    if (++f < 150) requestAnimationFrame(tick); else c.remove();
  })();
}

export const AGENTS = {
  supervisor: { name: "Supervisor", role: "Comprend la question, choisit l'intention et le périmètre", ic: "route" },
  research: { name: "Research / Retrieval", role: "Recherche hybride BM25 + bge-m3 (RRF)", ic: "search" },
  rerank_qc: { name: "Reranking & contrôle", role: "Cross-encoder + détection hors corpus", ic: "filter" },
  knowledge_graph: { name: "Knowledge Graph", role: "Concepts, chemins et relations", ic: "graph" },
  reasoning: { name: "Reasoning", role: "Construit le contexte, repère les contradictions", ic: "brain" },
  generate: { name: "Teacher / Writer", role: "Rédige la réponse citée (LLM)", ic: "spark" },
  verify: { name: "Verification", role: "Vérifie chaque affirmation contre les sources", ic: "shield" },
  refuse: { name: "Refus contrôlé", role: "Répond honnêtement « pas dans vos documents »", ic: "x" },
};