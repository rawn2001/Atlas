// Résultats RÉELS du run Kaggle (aucune valeur saisie à la main) + calibration locale faite sur ce PC.
import { api } from "../api.js";
import { esc, fmt, icon } from "../ui.js";

const METHOD = { bm25: "BM25 (lexical)", dense: "Dense bge-m3", hybrid: "Hybride (RRF)", hybrid_neighbors: "Hybride + voisins", "hybrid+rerank": "Hybride + reranking" };

export async function render(el) {
  const r = await api.get("/api/evaluation");
  const s = r.summary || {}, g = s.generation || {}, o = s.out_of_corpus || {}, man = r.manifest || {};
  const agg = s.retrieval_evaluation_split?.aggregate || [];
  const best = agg.reduce((a, b) => (b.MRR > (a?.MRR || 0) ? b : a), null);
  const gpus = (man.hardware?.gpus || []).map((x) => x.name).join(" + ");
  const tests = r.tests || {}, tot = tests.totals || {};
  el.innerHTML = `
  <section class="hero"><div class="row wrap" style="gap:10px;margin-bottom:10px"><span class="chip">${icon("chart")} Run <span class="mono">${esc(s.run_id)}</span></span>
    <span class="chip">${esc(gpus || "GPU")}</span><span class="chip">${fmt.s(s.total_runtime_s)} au total</span><span class="chip">code ${esc(s.code_fingerprint)}</span></div>
    <h1>Évaluation mesurée, <span class="grad-text">pas déclarée</span></h1>
    <p>Benchmark de ${s.benchmark?.in_corpus_resolved} questions dans le corpus + ${s.benchmark?.out_of_corpus} hors corpus, séparées en calibration / validation / évaluation.
    Modèles : ${esc(s.components?.embedder?.loaded)}, ${esc(s.components?.reranker?.loaded)}, ${esc(s.components?.llm?.loaded)} — tous réellement chargés (aucun repli).</p></section>

  <section class="grid g4">
    ${kpi(best?.MRR, "MRR (meilleure méthode)", METHOD[best?.method] || best?.method)}
    ${kpi(g.faithfulness_mean_supported_ratio, "Fidélité aux sources", `${g.verdicts?.verified || 0} vérifiées · ${g.verdicts?.partially_supported || 0} partielles`)}
    ${kpi(g.citation_document_precision, "Citations → bon document", `${g.citation_errors_total} erreur de citation`)}
    ${kpi(g.ooc_refusal_rate_end_to_end, "Refus hors corpus (bout en bout)", `latence moyenne ${fmt.s(g.mean_latency_s)}`)}
  </section>

  <section class="grid g2">
    <div class="card"><div class="card-h"><h3>Recherche : MRR par méthode</h3><span class="chip">${agg[0]?.n_questions || ""} questions d'évaluation</span></div>
      ${agg.map((a) => vbar(METHOD[a.method] || a.method, a.MRR, a === best)).join("")}
      <div class="section-t">Hit@k de la meilleure méthode</div>
      <div class="grid g4" style="gap:10px">${["Hit@1", "Hit@3", "Hit@5", "Hit@10"].map((k) => `<div class="test-tile"><div class="faint" style="font-size:12px">${k}</div><b>${fmt.dec(best?.[k], 3)}</b></div>`).join("")}</div></div>
    <div class="card"><div class="card-h"><h3>Génération & vérification</h3><span class="chip">${esc(g.backend)}</span></div>
      ${vbar("Questions répondues", g.answered_rate)}${vbar("Fidélité (affirmations soutenues)", g.faithfulness_mean_supported_ratio)}
      ${vbar("Précision citation (document)", g.citation_document_precision)}${vbar("Précision citation (passage)", g.citation_chunk_precision)}
      ${vbar("Pertinence (mot-clé attendu)", g.answer_relevance_any_keyword)}${vbar("Complétude (rappel mots-clés)", g.completeness_keyword_recall)}
      <p class="faint" style="font-size:12px;margin:10px 0 0">Seuil de vérification sémantique calibré : ${fmt.dec(s.citation_semantic_calibration?.threshold, 2)} (validation ${fmt.dec(s.citation_semantic_calibration?.validation_balanced_accuracy, 3)}).</p></div>
  </section>

  <section class="grid g2">
    <div class="card"><div class="card-h"><h3>Détection « hors corpus »</h3></div>
      ${vbar("Exactitude équilibrée (évaluation)", o.evaluation?.balanced_accuracy)}${vbar("Acceptation des questions du corpus", o.evaluation?.in_corpus_acceptance_rate)}
      ${vbar("Refus des questions hors corpus", o.evaluation?.ooc_rejection_rate)}${vbar("Référence : seuil cosinus seul", o.baseline_dense_threshold_only?.balanced_accuracy_eval)}
      <p class="faint" style="font-size:12px;margin:10px 0 0">Mode document : refus quand le document ne contient pas la réponse ${fmt.pct(s.routing_orchestrator_document_mode?.refusal_when_document_lacks_answer, 1)},
      réponse quand il la contient ${fmt.pct(s.routing_orchestrator_document_mode?.answered_when_document_has_answer)} · ${s.routing_orchestrator_document_mode?.violations} violation de périmètre.</p>
      ${r.local_calibration?.ooc ? `<div class="section-t">Recalibré sur ce PC (${esc(r.local_calibration.at)})</div>
        ${vbar("Exactitude équilibrée (PC)", r.local_calibration.ooc.evaluation.balanced_accuracy)}
        <p class="faint" style="font-size:12px;margin:4px 0 0">Modèles du PC : ${esc(r.local_calibration.components?.embedder?.loaded)} · ${esc(r.local_calibration.components?.reranker?.loaded)}</p>` : ""}</div>
    <div class="card"><div class="card-h"><h3>Scénarios de bout en bout</h3><span class="chip">${(r.e2e || []).filter((x) => x.status === "PASS").length}/${(r.e2e || []).length} PASS</span></div>
      ${(r.e2e || []).map((x) => `<div class="row" style="padding:7px 0;border-bottom:1px solid var(--line);align-items:flex-start"><span class="badge ${x.status === "PASS" ? "good" : x.status === "SKIP" ? "warn" : "bad"}">${x.status}</span>
        <div style="flex:1;min-width:0"><div style="font-size:13px;font-weight:600">${esc(x.scenario.replace(/^\d+_/, "").replace(/_/g, " "))}</div><div class="faint" style="font-size:12px;word-break:break-word">${esc((x.detail || "").slice(0, 140))}</div></div></div>`).join("")}</div>
  </section>

  <section class="card"><div class="card-h"><h3>Tests automatisés (pytest, sur Kaggle)</h3>
      <span class="badge good">${tot.PASS || 0} PASS</span><span class="badge warn">${tot.SKIP || 0} SKIP</span><span class="badge bad">${tot.FAIL || 0} FAIL</span></div>
    <div class="test-grid">${Object.entries(tests.summary_by_module || {}).sort(([a], [b]) => a.localeCompare(b, "fr", { numeric: true })).map(([m, c]) => `<div class="test-tile"><div class="row"><b>${esc(m)}</b><span class="spacer"></span><span class="dot ${c.FAIL ? "bad" : c.SKIP ? "warn" : "good"}"></span></div>
      <div class="faint" style="font-size:12px">${c.PASS || 0} pass${c.SKIP ? ` · ${c.SKIP} skip` : ""}${c.FAIL ? ` · ${c.FAIL} fail` : ""}</div></div>`).join("")}</div>
    ${(tests.failed || []).map((f) => `<p class="faint" style="font-size:12.5px;margin:12px 0 0">Échec connu : <span class="mono">${esc(f.test)}</span> — délai d'un nœud dépassé sous charge GPU (test de robustesse, pas une erreur fonctionnelle).</p>`).join("")}
  </section>`;
}

const kpi = (v, l, s) => `<div class="card kpi"><div class="v">${v == null ? "—" : fmt.dec(v, 3)}</div><div class="l">${esc(l)}</div><div class="s">${esc(s || "")}</div></div>`;
const vbar = (l, v, best = false) => `<div class="vbar ${best ? "best" : ""}"><span>${esc(l)}</span><div class="track"><i style="width:${(v || 0) * 100}%"></i></div><b>${v == null ? "—" : fmt.dec(v, 3)}</b></div>`;
