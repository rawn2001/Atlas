"""M9 — Orchestration multi-agents.

Choix d'architecture : UN orchestrateur (graphe LangGraph à état partagé) dont chaque nœud joue le rôle d'un agent
spécialisé et appelle de VRAIS outils Python (aucun agent « décoratif ») :

  supervisor ─► research ─► rerank_qc ─┬─► knowledge_graph ─► reasoning ─► generate ─► verify ─► END
     (plan)     (retrieval   (Retrieval │  (KG Agent)          (Reasoning/  (Teacher/     (Verification
                 agent +      Agent +    │                      contexte)    Summary agent  Agent)
                 Research     contrôle   └─► refuse (hors corpus / aucune preuve) ─► END
                 agent)       hors corpus)

Chaque nœud : délai maximal (timeout), capture des erreurs dans l'état, trace horodatée. Si LangGraph n'est pas
installé, le même graphe de fonctions est exécuté séquentiellement (même code, même trace).
"""

from __future__ import annotations

import concurrent.futures as cf
import time
from typing import Any, Callable, TypedDict

from core.io import get_logger

log = get_logger("agents")


class AgentState(TypedDict, total=False):
    question: str
    mode: str
    document_ids: list[str] | None
    notebook_id: str | None
    fmt: str | None
    plan: Any
    scope: Any
    candidates: list
    targets: dict
    ranked: list
    ooc: dict
    graph: dict
    context: Any
    answer: Any
    verification: Any
    errors: list
    trace: list
    route: str


OPTIONAL_NODES = {"knowledge_graph"}     # enrichissement : en cas d'échec, on continue sans lui (dégradation contrôlée)


def _timed(name: str, agent: str, fn: Callable[[dict], dict], timeout_s: float,
           emit: Callable[[dict], None] | None = None) -> Callable[[dict], dict]:
    fail_route = {} if name in OPTIONAL_NODES else {"route": "refuse"}

    def run(state: dict) -> dict:
        t0 = time.perf_counter()
        if emit:
            emit({"event": "node_start", "node": name, "agent": agent})
        pool = cf.ThreadPoolExecutor(max_workers=1)
        try:
            update = pool.submit(fn, state).result(timeout=timeout_s) or {}
            status = "ok"
        except cf.TimeoutError:
            update, status = {"errors": state.get("errors", []) + [f"{name}: délai dépassé ({timeout_s}s)"], **fail_route}, "timeout"
        except Exception as exc:   # l'erreur est consignée et le workflow bascule vers un refus contrôlé
            log.exception("nœud %s en échec", name)
            update, status = {"errors": state.get("errors", []) + [f"{name}: {type(exc).__name__}: {exc}"], **fail_route}, "error"
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        step = {"node": name, "agent": agent, "status": status, "seconds": round(time.perf_counter() - t0, 4),
                "summary": update.pop("_summary", "")}
        if emit:
            emit({"event": "node_end", **step})
        return {**update, "trace": state.get("trace", []) + [step]}
    return run


class Orchestrator:
    """`tools` est une instance de KnowledgePlatform (outils réels : retrieval, reranker, graphe, générateur…)."""

    NODES = [("supervisor", "Supervisor Agent"), ("research", "Research/Retrieval Agent"), ("rerank_qc", "Retrieval Agent (reranking + QC)"),
             ("knowledge_graph", "Knowledge Graph Agent"), ("reasoning", "Reasoning Agent"), ("generate", "Teacher/Summary Agent"),
             ("verify", "Verification Agent"), ("refuse", "Supervisor Agent (refus)")]

    def __init__(self, tools, timeout_s: float = 120, use_langgraph: bool = True) -> None:
        self.t, self.timeout_s = tools, timeout_s
        self.on_event: Callable[[dict], None] | None = None      # écouteur (interface web : suivi des agents en direct)
        self.fns = {n: _timed(n, a, getattr(self, f"_n_{n}"), timeout_s, self._emit) for n, a in self.NODES}
        self.engine = "sequential"
        self.app = None
        if use_langgraph:
            try:
                from langgraph.graph import END, StateGraph
                g = StateGraph(AgentState)
                for n, _ in self.NODES:
                    g.add_node(n, self.fns[n])
                g.set_entry_point("supervisor")
                g.add_conditional_edges("supervisor", lambda s: s.get("route", "research"), {"research": "research", "refuse": "refuse"})
                g.add_conditional_edges("research", lambda s: s.get("route", "rerank_qc"), {"rerank_qc": "rerank_qc", "refuse": "refuse"})
                g.add_conditional_edges("rerank_qc", lambda s: s.get("route", "knowledge_graph"), {"knowledge_graph": "knowledge_graph", "refuse": "refuse"})
                g.add_edge("knowledge_graph", "reasoning")
                g.add_conditional_edges("reasoning", lambda s: s.get("route", "generate"), {"generate": "generate", "refuse": "refuse"})
                g.add_conditional_edges("generate", lambda s: s.get("route", "verify"), {"verify": "verify", "refuse": "refuse"})
                g.add_edge("verify", END)
                g.add_edge("refuse", END)
                self.app = g.compile()
                self.engine = "langgraph"
            except ImportError:
                log.warning("LangGraph absent : exécution séquentielle équivalente")

    def _emit(self, ev: dict) -> None:
        if self.on_event is not None:
            try:
                self.on_event(ev)
            except Exception:       # un écouteur défaillant ne doit jamais casser le raisonnement
                log.exception("écouteur d'événements en échec")

    def run(self, question: str, mode: str = "GLOBAL", document_ids: list[str] | None = None, notebook_id: str | None = None,
            fmt: str | None = None) -> dict:
        state: AgentState = {"question": question, "mode": mode, "document_ids": document_ids, "notebook_id": notebook_id,
                             "fmt": fmt, "errors": [], "trace": []}
        if self.app is not None:
            return self.app.invoke(state)
        order = ["supervisor", "research", "rerank_qc", "knowledge_graph", "reasoning", "generate", "verify"]
        i = 0
        while i < len(order):
            state.update(self.fns[order[i]](state))
            if state.get("route") == "refuse" and order[i] != "verify":
                state.update(self.fns["refuse"](state))
                break
            i += 1
        return state

    # ======================================================================= nœuds (agents)
    def _n_supervisor(self, s: dict) -> dict:
        plan = self.t.router.plan(s["question"], s["mode"], s.get("document_ids"), s.get("notebook_id"))
        scope = self.t.router.scope_from_plan(plan)
        route = "research"
        if not self.t.store.allowed_ids(scope):
            route = "refuse"
        return {"plan": plan, "scope": scope, "route": route,
                "_summary": f"intent={plan.intent} lang={plan.language} scope={plan.scope['mode']} subq={len(plan.sub_questions)}"}

    def _n_research(self, s: dict) -> dict:
        plan, scope = s["plan"], s["scope"]
        cands, targets = self.t.multi_retrieve(plan, scope)
        return {"candidates": cands, "targets": targets, "route": "rerank_qc" if cands else "refuse",
                "_summary": f"{len(cands)} candidats, cibles={list(targets)}"}

    def _n_rerank_qc(self, s: dict) -> dict:
        plan = s["plan"]
        ranked, ooc = self.t.rerank_and_check(plan.resolved_question, s["candidates"], plan.top_k, s["scope"])
        if plan.comparison_targets:
            # comparaison : le contrôle porte sur CHAQUE objet comparé (une question courte « Compare X et Y » sort de
            # la distribution de calibration ; X ou Y absent → réponse partielle signalée, tous absents → refus)
            per = {}
            for t in plan.comparison_targets:
                _, info = self.t.rerank_and_check(t, [(c, sc, "retrieval") for c, sc in (s.get("targets") or {}).get(t, [])] or s["candidates"],
                                                  plan.top_k, s["scope"])
                per[t] = info["p_in_corpus"] >= self.t.ooc.threshold if self.t.ooc.calibrated else not info["out_of_corpus"]
            ooc["targets_in_corpus"] = per
            ooc["missing_targets"] = [t for t, ok in per.items() if not ok]
            ooc["out_of_corpus"] = not any(per.values())
        route = "refuse" if ooc["out_of_corpus"] else "knowledge_graph"
        return {"ranked": ranked, "ooc": ooc, "route": route, "_summary": f"top={ranked[0][0] if ranked else None} ooc={ooc['out_of_corpus']} p={ooc['p_in_corpus']:.2f}"}

    def _n_knowledge_graph(self, s: dict) -> dict:
        g = self.t.graph_insights(s["plan"], s["scope"])
        return {"graph": g, "_summary": f"concepts={len(g.get('concepts', []))} path={'oui' if g.get('path') else 'non'}"}

    def _n_reasoning(self, s: dict) -> dict:
        missing = set((s.get("ooc") or {}).get("missing_targets", []))
        targets = {t: v for t, v in (s.get("targets") or {}).items() if t not in missing}
        ctx = self.t.context_builder.build(s["plan"].resolved_question, s["scope"], s["ranked"], s["plan"].sub_questions,
                                           targets or None)
        ctx.graph_facts = list(dict.fromkeys(ctx.graph_facts + s.get("graph", {}).get("facts", [])))[:12]
        return {"context": ctx, "route": "generate" if ctx.evidence else "refuse",
                "_summary": f"{len(ctx.evidence)} preuves, {ctx.token_count}/{ctx.token_budget} tokens, contradictions={len(ctx.contradictions)}"}

    def _n_generate(self, s: dict) -> dict:
        p = s["plan"]
        ans = self.t.generator.generate(s["context"], p.language, p.intent, s.get("fmt"))
        route = "verify"
        missing = (s.get("ooc") or {}).get("missing_targets") or []
        if missing and not ans.refused:
            label = "Informations manquantes" if p.language == "fr" else "Missing information"
            what = "absent(s) des documents autorisés" if p.language == "fr" else "not found in the authorised documents"
            ans.text += f"\n\n**{label}** : {', '.join(missing)} — {what}."
            ans.missing += missing
        return {"answer": ans, "route": route, "_summary": f"backend={ans.backend} citations={ans.citations}"}

    def _n_verify(self, s: dict) -> dict:
        from citations.verifier import build_citations
        ctx, ans = s["context"], s["answer"]
        cits = build_citations(ctx.evidence, self.t.store)
        rep = self.t.verifier.verify(ans.text, {k: v for k, v in cits.items()}, s["scope"])
        if rep.should_refuse and not ans.refused:
            ref = self.t.generator.refuse(ans.language, f"réponse insuffisamment fondée ({rep.verdict}, {rep.supported_ratio:.0%} soutenues)")
            ref.draft_withheld = ans.text          # brouillon conservé pour audit (non présenté comme réponse)
            ref.text += "\n\n" + ("(Brouillon non publié : voir la trace de vérification.)" if ans.language == "fr" else "(Draft withheld: see verification trace.)")
            return {"answer": ref, "verification": rep, "_summary": f"REFUS verdict={rep.verdict}"}
        return {"verification": rep, "_summary": f"verdict={rep.verdict} soutenues={rep.supported_ratio:.0%} erreurs={len(rep.citation_errors)}"}

    def _n_refuse(self, s: dict) -> dict:
        plan = s.get("plan")
        lang = plan.language if plan else "fr"
        reason = "; ".join(s.get("errors", [])) or ("question hors corpus" if s.get("ooc", {}).get("out_of_corpus") else "aucune preuve dans le périmètre")
        return {"answer": self.t.generator.refuse(lang, reason), "_summary": reason}
