import { api } from "../api.js";
import { esc, fmt, icon } from "../ui.js";

export async function render(el) {
  const s = await api.get("/api/system");
  const h = s.hardware || {}, c = s.components || {};
  const comp = (title, x, extra = "") => `<div class="card"><div class="card-h"><h3>${title}</h3><span class="badge ${x?.is_fallback ? "warn" : "good"}">${x?.is_fallback ? "repli" : "actif"}</span></div>
    <div style="font-weight:600">${esc(x?.loaded || "—")}</div><div class="faint" style="font-size:12.5px">demandé : ${esc(x?.requested || "—")} · appareil : ${esc(x?.device || "—")}</div>
    ${x?.error || (x?.errors || []).length ? `<div class="refusal" style="margin-top:10px;font-size:12.5px">${esc(x.error || x.errors.join(" ; "))}</div>` : ""}${extra}</div>`;
  el.innerHTML = `
  <section class="grid g4">
    <div class="card kpi"><div class="v" style="font-size:20px">${esc((h.gpus || [])[0]?.name || "Aucun GPU CUDA")}</div><div class="l">Carte graphique</div><div class="s">${(h.gpus || [])[0] ? `${fmt.dec(h.gpus[0].vram_free_gb, 1)} / ${fmt.dec(h.gpus[0].vram_total_gb, 1)} Go libres` : esc(h.torch_error || "PyTorch sans CUDA")}</div></div>
    <div class="card kpi"><div class="v">${fmt.dec(h.ram_total_gb, 1)} Go</div><div class="l">Mémoire vive</div><div class="s">${fmt.dec(h.ram_available_gb, 1)} Go disponibles · ${h.cpu_count} cœurs</div></div>
    <div class="card kpi"><div class="v" style="font-size:20px">${esc(s.database?.label)}</div><div class="l">Base applicative</div><div class="s mono">${esc(s.database?.host || "fichier local")}</div></div>
    <div class="card kpi"><div class="v" style="font-size:20px">${s.neo4j?.connected ? "Neo4j connecté" : s.neo4j?.configured ? "Neo4j injoignable" : "Neo4j non configuré"}</div><div class="l">Base graphe</div><div class="s">${esc(s.neo4j?.uri_host || "NetworkX local actif")}</div></div>
  </section>
  <section class="grid g3">
    ${comp("Embeddings", c.embedder, `<p class="faint" style="font-size:12px;margin:8px 0 0">Recherche dense + vérification sémantique des citations.</p>`)}
    ${comp("Reranker", c.reranker, `<p class="faint" style="font-size:12px;margin:8px 0 0">Sur CPU par défaut : la VRAM (4 Go) est réservée à bge-m3 et au LLM.</p>`)}
    ${comp("LLM", c.llm, `<p class="faint" style="font-size:12px;margin:8px 0 0">Ollama · contexte ${esc(s.config?.llm?.num_ctx)} tokens · température ${esc(s.config?.llm?.temperature)}</p>`)}
  </section>
  <section class="grid g3">
    <div class="card"><div class="card-h"><h3>OCR des nouveaux documents</h3><span class="badge ${s.light_ocr?.available ? "good" : "warn"}">${s.light_ocr?.available ? esc(s.light_ocr.engine) : "indisponible"}</span></div>
      <p class="faint" style="font-size:12.5px;margin:0">Corpus d'origine : DeepSeek-OCR sur Kaggle (T4). Sur ce PC : ${esc(s.light_ocr?.detail)}.</p></div>
    <div class="card"><div class="card-h"><h3>Détecteur hors corpus</h3><span class="badge ${c.ooc?.calibrated ? "good" : "warn"}">${c.ooc?.calibrated ? "calibré" : "non calibré"}</span></div>
      <p class="faint" style="font-size:12.5px;margin:0">Régression logistique sur 6 signaux (BM25, dense, reranker, couverture du vocabulaire…). Seuil ${fmt.dec(c.ooc?.threshold, 3)}.</p></div>
    <div class="card"><div class="card-h"><h3>Index</h3><span class="chip">${esc(c.orchestrator)}</span></div>
      ${(s.index_actions || []).map((a) => `<div class="faint mono" style="font-size:12px">${esc(a)}</div>`).join("")}</div>
  </section>
  <section class="card"><div class="card-h"><h3>Configuration utilisée</h3><span class="chip">${icon("file")} configs/config.yaml</span></div>
    <pre class="cypher" style="color:var(--text-2);max-height:360px;overflow:auto">${esc(JSON.stringify(s.config, null, 2))}</pre></section>`;
}
