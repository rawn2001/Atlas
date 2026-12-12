// Point d'entrée : authentification, chargement des modèles, coque de l'application et routage par hash.
import { api, session } from "./api.js";
import { $, $$, esc, icon, LOGO, toast } from "./ui.js";
import * as Dashboard from "./pages/dashboard.js";
import * as Library from "./pages/library.js";
import * as DocumentPage from "./pages/document.js";
import * as Chat from "./pages/chat.js";
import * as Upload from "./pages/upload.js";
import * as Graph from "./pages/graph.js";
import * as Studio from "./pages/studio.js";
import * as Evaluation from "./pages/evaluation.js";
import * as System from "./pages/system.js";

const root = $("#root");
export const state = { user: null, docs: null, status: null };

const ROUTES = [
  { path: "dashboard", title: "Tableau de bord", ic: "home", mod: Dashboard, group: "Espace" },
  { path: "chat", title: "Assistant", ic: "chat", mod: Chat, group: "Espace" },
  { path: "library", title: "Bibliothèque", ic: "library", mod: Library, group: "Espace" },
  { path: "upload", title: "Importer", ic: "upload", mod: Upload, group: "Espace" },
  { path: "graph", title: "Knowledge Graph", ic: "graph", mod: Graph, group: "Explorer" },
  { path: "studio", title: "Studio", ic: "studio", mod: Studio, group: "Explorer" },
  { path: "evaluation", title: "Évaluation", ic: "chart", mod: Evaluation, group: "Projet" },
  { path: "system", title: "Système & modèles", ic: "cpu", mod: System, group: "Projet" },
  { path: "document", title: "Document", ic: "file", mod: DocumentPage, hidden: true },
];

export async function getDocs(force = false) {
  if (!state.docs || force) state.docs = await api.get("/api/documents");
  return state.docs;
}

export function navigate(hash) { location.hash = hash; }

// ============================================================ authentification
function authView() {
  root.innerHTML = `
  <div class="auth">
    <section class="auth-hero">
      <canvas id="constellation"></canvas>
      <div class="brand">${LOGO}<span>Atlas</span></div>
      <div>
        <div class="chip" style="margin-bottom:18px">${icon("spark")} Personal Knowledge &amp; Reasoning Agent</div>
        <h1>Vos cours deviennent une <span class="grad-text">mémoire qui raisonne</span>.</h1>
        <p class="lead">Posez une question : des agents spécialisés cherchent dans vos documents, relient les concepts dans un graphe de connaissances,
        rédigent une réponse et vérifient chaque phrase — avec le document et la page exacts.</p>
        <div class="auth-stats" id="auth-stats">
          <div class="auth-stat"><b>27</b><span>documents analysés</span></div>
          <div class="auth-stat"><b>636</b><span>passages indexés</span></div>
          <div class="auth-stat"><b>7</b><span>agents coopératifs</span></div>
          <div class="auth-stat"><b>4 367</b><span>nœuds de graphe</span></div>
        </div>
      </div>
      <div class="faint" style="font-size:12.5px">RAG hybride · bge-m3 · reranker · LangGraph · Neo4j · Qwen2.5 · DeepSeek-OCR</div>
    </section>
    <section class="auth-panel">
      <div class="auth-card col" style="gap:18px">
        <div><h2 id="auth-title">Bon retour 👋</h2><p class="muted" style="margin:6px 0 0" id="auth-sub">Connectez-vous pour retrouver vos documents et vos conversations.</p></div>
        <div class="tabs"><button class="tab on" data-tab="login">Connexion</button><button class="tab" data-tab="register">Inscription</button></div>
        <form id="auth-form" class="col" autocomplete="on">
          <label class="field reg hidden">Nom complet<input class="input" name="full_name" placeholder="Samâa Zili" autocomplete="name"></label>
          <label class="field">Adresse e-mail<input class="input" name="email" type="email" placeholder="vous@esprit.tn" required autocomplete="email"></label>
          <label class="field">Mot de passe<input class="input" name="password" type="password" placeholder="••••••••" required autocomplete="current-password"></label>
          <div class="faint reg hidden" style="font-size:12px;margin-top:-4px">8 caractères minimum, au moins une lettre et un chiffre.</div>
          <div class="form-err" id="auth-err"></div>
          <button class="btn primary" style="height:44px" type="submit" id="auth-btn">Se connecter</button>
        </form>
        <div class="db-pill" id="db-pill"><span class="spinner"></span> Vérification de la base de données…</div>
      </div>
    </section>
  </div>`;
  constellation($("#constellation"));
  let mode = "login";
  $$(".tab", root).forEach((t) => t.onclick = () => {
    mode = t.dataset.tab;
    $$(".tab", root).forEach((x) => x.classList.toggle("on", x === t));
    $$(".reg", root).forEach((x) => x.classList.toggle("hidden", mode !== "register"));
    $("#auth-btn").textContent = mode === "login" ? "Se connecter" : "Créer mon compte";
    $("#auth-title").textContent = mode === "login" ? "Bon retour 👋" : "Créer un compte";
    $("#auth-sub").textContent = mode === "login" ? "Connectez-vous pour retrouver vos documents et vos conversations." : "Votre espace personnel : vos imports restent privés.";
    $("#auth-err").textContent = "";
  });
  $("#auth-form").onsubmit = async (e) => {
    e.preventDefault();
    const fd = Object.fromEntries(new FormData(e.target));
    const btn = $("#auth-btn"); btn.disabled = true; $("#auth-err").textContent = "";
    try {
      const res = mode === "login" ? await api.post("/api/auth/login", { email: fd.email, password: fd.password })
        : await api.post("/api/auth/register", fd);
      session.set(res);
      state.user = res.user;
      toast(mode === "login" ? `Bienvenue ${res.user.full_name.split(" ")[0]} !` : "Compte créé. Bienvenue !", "ok");
      location.hash = "#/dashboard";
      boot();
    } catch (err) {
      $("#auth-err").textContent = err.message;
    } finally { btn.disabled = false; }
  };
  api.get("/api/status").then((s) => {
    const db = s.database || {};
    $("#db-pill").innerHTML = `<span class="dot ${db.backend === "postgresql" ? "good" : "warn"}"></span> ${icon("db")} ${esc(db.label)}${db.host ? ` · <span class="mono">${esc(db.host)}</span>` : ""}`;
    $("#db-pill svg").style.cssText = "width:15px;height:15px";
  }).catch(() => { $("#db-pill").innerHTML = '<span class="dot bad"></span> Serveur injoignable'; });
}

function constellation(c) {
  const ctx = c.getContext("2d");
  let W, H, pts;
  const resize = () => {
    W = c.width = c.offsetWidth * devicePixelRatio; H = c.height = c.offsetHeight * devicePixelRatio;
    pts = Array.from({ length: 70 }, () => ({ x: Math.random() * W, y: Math.random() * H, vx: (Math.random() - .5) * .35, vy: (Math.random() - .5) * .35, r: Math.random() * 2 + 1 }));
  };
  resize(); addEventListener("resize", resize);
  (function draw() {
    if (!c.isConnected) return;
    ctx.clearRect(0, 0, W, H);
    const D = 150 * devicePixelRatio;
    for (const p of pts) { p.x += p.vx; p.y += p.vy; if (p.x < 0 || p.x > W) p.vx *= -1; if (p.y < 0 || p.y > H) p.vy *= -1; }
    for (let i = 0; i < pts.length; i++) for (let j = i + 1; j < pts.length; j++) {
      const a = pts[i], b = pts[j], d = Math.hypot(a.x - b.x, a.y - b.y);
      if (d < D) { ctx.strokeStyle = `rgba(139,123,255,${(1 - d / D) * .35})`; ctx.lineWidth = devicePixelRatio; ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke(); }
    }
    for (const p of pts) { ctx.fillStyle = "rgba(51,209,240,.8)"; ctx.beginPath(); ctx.arc(p.x, p.y, p.r * devicePixelRatio, 0, 7); ctx.fill(); }
    requestAnimationFrame(draw);
  })();
}

// ============================================================ chargement des modèles
async function waitReady() {
  let st = await api.get("/api/status");
  if (st.phase === "ready") return st;
  root.innerHTML = `<div class="loader"><div class="box">
      <div class="orbit"><i></i><i></i><i></i></div>
      <h2>Préparation de votre espace de connaissances</h2>
      <p class="muted" id="ld-msg" style="margin:10px 0 4px">${esc(st.message)}</p>
      <p class="faint mono" id="ld-t" style="font-size:12px"></p>
      <p class="faint" style="font-size:12.5px;margin-top:18px">Premier lancement : import des résultats Kaggle, embeddings bge-m3 et graphe (quelques minutes).
      Les lancements suivants rechargent les index depuis le disque.</p></div></div>`;
  while (st.phase !== "ready") {
    if (st.phase === "error") {
      $("#ld-msg").innerHTML = `<span style="color:var(--bad)">Échec du chargement : ${esc(st.error)}</span><br>Consultez la console du serveur.`;
      throw new Error(st.error);
    }
    await new Promise((r) => setTimeout(r, 1200));
    st = await api.get("/api/status");
    $("#ld-msg").textContent = st.message; $("#ld-t").textContent = `${Math.round(st.elapsed_s)} s`;
  }
  return st;
}

// ============================================================ coque
function shell() {
  const u = state.user;
  const groups = [...new Set(ROUTES.filter((r) => !r.hidden).map((r) => r.group))];
  root.innerHTML = `
  <div class="app">
    <aside class="sidebar">
      <div class="brand">${LOGO}<div><div>Atlas</div><div class="faint" style="font-size:11px;font-family:var(--font);font-weight:500">Knowledge &amp; Reasoning Agent</div></div></div>
      <nav class="nav col" style="gap:2px">
        ${groups.map((g) => `<div class="nav-label">${g}</div>` + ROUTES.filter((r) => r.group === g && !r.hidden)
          .map((r) => `<a href="#/${r.path}" data-path="${r.path}">${icon(r.ic)}<span>${r.title}</span></a>`).join("")).join("")}
      </nav>
      <div class="user-box">
        <div class="avatar">${esc((u.full_name || "?").split(" ").map((x) => x[0]).join("").slice(0, 2).toUpperCase())}</div>
        <div class="who"><b>${esc(u.full_name)}</b><span>${esc(u.email)}</span></div>
        <button class="icon-btn" id="theme" title="Thème clair / sombre">${icon(document.documentElement.dataset.theme === "dark" ? "sun" : "moon")}</button>
        <button class="icon-btn" id="logout" title="Se déconnecter">${icon("logout")}</button>
      </div>
    </aside>
    <main class="main">
      <header class="topbar"><h2 id="page-title"></h2><div class="status-pills" id="pills"></div></header>
      <div id="page" class="page"></div>
    </main>
  </div>`;
  $("#logout").onclick = () => { session.clear(); state.user = null; location.hash = "#/login"; boot(); };
  $("#theme").onclick = () => {
    const t = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = t; localStorage.setItem("atlas.theme", t);
    $("#theme").innerHTML = icon(t === "dark" ? "sun" : "moon");
  };
  pills();
}

async function pills() {
  try {
    const d = await api.get("/api/system");
    const c = d.components || {};
    const pill = (ok, label, title) => `<span class="chip" title="${esc(title)}"><span class="dot ${ok}"></span>${esc(label)}</span>`;
    const emb = c.embedder || {}, llm = c.llm || {}, rr = c.reranker || {};
    $("#pills").innerHTML = [
      pill(emb.is_fallback ? "warn" : "good", emb.is_fallback ? "Embeddings : repli LSA" : `bge-m3 · ${String(emb.device || "").startsWith("cuda") ? "GPU" : "CPU"}`, emb.error || emb.loaded),
      pill(rr.is_fallback ? "warn" : "good", rr.is_fallback ? "Reranker : repli lexical" : `Reranker · ${String(rr.device || "").startsWith("cuda") ? "GPU" : "CPU"}`, rr.error || rr.loaded),
      pill(llm.is_fallback ? "warn" : "good", llm.is_fallback ? "LLM : mode extractif" : String(llm.loaded || "").replace("ollama:", "Qwen · "), (llm.errors || []).join(" ; ") || llm.loaded),
      pill(d.neo4j?.connected ? "good" : d.neo4j?.configured ? "bad" : "warn", d.neo4j?.connected ? "Neo4j" : "Neo4j : non connecté", d.neo4j?.detail || ""),
      pill(d.database?.backend === "postgresql" ? "good" : "warn", d.database?.backend === "postgresql" ? "Neon" : "SQLite", d.database?.label),
    ].join("");
  } catch { /* le serveur affichera l'erreur dans la page */ }
}

let current = null;
async function route() {
  if (!state.user || !$("#page")) return;
  const [path, ...params] = (location.hash.replace(/^#\/?/, "") || "dashboard").split("/");
  const r = ROUTES.find((x) => x.path === path) || ROUTES[0];
  $$(".nav a").forEach((a) => a.classList.toggle("on", a.dataset.path === (r.hidden ? "library" : r.path)));
  $("#page-title").textContent = r.title;
  const page = $("#page");
  page.className = "page" + (r.full || r.mod.full ? " full" : "");
  page.innerHTML = `<div class="skeleton" style="height:120px"></div><div class="grid g3"><div class="skeleton" style="height:160px"></div><div class="skeleton" style="height:160px"></div><div class="skeleton" style="height:160px"></div></div>`;
  if (current?.unmount) current.unmount();
  current = r.mod;
  try {
    await r.mod.render(page, params.map(decodeURIComponent), { state, getDocs, navigate, setTitle: (t) => ($("#page-title").textContent = t) });
  } catch (e) {
    console.error(e);
    page.innerHTML = `<div class="card"><h3>Impossible d'afficher cette page</h3><p class="muted">${esc(e.message)}</p></div>`;
  }
}

async function boot() {
  const s = session.get();
  if (!s?.token) { authView(); return; }
  try {
    await waitReady();
    state.user = await api.get("/api/auth/me");
  } catch (e) {
    if (e.status === 401) { session.clear(); authView(); }
    return;
  }
  shell();
  if (!location.hash || location.hash === "#/login") location.hash = "#/dashboard";
  else route();
}

addEventListener("hashchange", route);
boot();
