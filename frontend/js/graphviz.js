// Rendu de graphes avec vis-network (embarqué), aux couleurs du thème.
import { domain, esc } from "./ui.js";

const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

export function documentNetwork(container, data, { minScore = 0, onNode, onEdge } = {}) {
  const maxScore = Math.max(1, ...data.edges.map((e) => e.score));
  // « colonne vertébrale » : les 2 liens les plus forts de chaque document restent toujours visibles
  const best = new Set();
  for (const n of data.nodes) data.edges.filter((e) => e.source === n.id || e.target === n.id).slice(0, 2).forEach((e) => best.add(e));
  const edges = data.edges.filter((e) => e.score >= minScore || best.has(e));
  const linked = new Set(edges.flatMap((e) => [e.source, e.target]));
  const nodes = new vis.DataSet(data.nodes.map((n) => ({
    id: n.id, label: wrap(n.title, 22), value: n.chunks, shape: "dot",
    color: { background: domain(n.domain).hex, border: n.mine ? "#ffffff" : domain(n.domain).hex, highlight: { background: "#ffffff", border: domain(n.domain).hex } },
    borderWidth: n.mine ? 3 : 1, opacity: linked.has(n.id) || !edges.length ? 1 : .45,
    font: { color: css("--text"), size: 13, face: "Inter, Segoe UI, sans-serif", strokeWidth: 3, strokeColor: css("--bg-2") },
    title: tip(`<b>${esc(n.title)}</b><br>${esc(domain(n.domain).label)} · ${n.file_type?.toUpperCase()} · ${n.chunks} passages${n.mine ? "<br><i>Votre import</i>" : ""}`),
  })));
  const ed = new vis.DataSet(edges.map((e, i) => ({
    id: i, from: e.source, to: e.target, value: e.score, _e: e,
    color: { color: e.similar_chunks ? "rgba(255,196,107,.55)" : "rgba(139,123,255,.35)", highlight: "#33d1f0" },
    dashes: !e.shared_concepts, smooth: { type: "continuous" },
    title: tip(`<b>${e.shared_concepts} concepts partagés</b>${e.similar_chunks ? ` · ${e.similar_chunks} passage(s) similaires (bge-m3)` : ""}<br>${esc(e.examples.slice(0, 6).join(", "))}`),
  })));
  const net = new vis.Network(container, { nodes, edges: ed }, {
    nodes: { scaling: { min: 12, max: 34 } },
    edges: { scaling: { min: 1, max: 9 }, selectionWidth: 2 },
    physics: { solver: "forceAtlas2Based", forceAtlas2Based: { gravitationalConstant: -60, springLength: 140, springConstant: .04 }, stabilization: { iterations: 250 } },
    interaction: { hover: true, tooltipDelay: 120 },
  });
  net.on("click", (p) => {
    if (p.nodes.length && onNode) onNode(p.nodes[0]);
    else if (p.edges.length && onEdge) onEdge(ed.get(p.edges[0])._e);
  });
  net._maxScore = maxScore;
  return net;
}

export function conceptNetwork(container, data, { onNode } = {}) {
  const maxDf = Math.max(1, ...data.nodes.map((n) => n.df || 1));
  const nodes = new vis.DataSet(data.nodes.map((n) => {
    const isDoc = n.label === "Document";
    return {
      id: n.id, label: wrap(n.name, 18), shape: isDoc ? "box" : "dot", value: isDoc ? 30 : 6 + 20 * ((n.df || 1) / maxDf),
      color: isDoc ? { background: "#8b7bff", border: "#8b7bff" } : n.label === "Entity" ? { background: "#ffc46b", border: "#ffc46b" } : { background: "#33d1f0", border: "#33d1f0" },
      font: isDoc ? { color: "#fff", size: 14, face: "Space Grotesk, Inter, sans-serif" } : { color: css("--text"), size: 12, strokeWidth: 3, strokeColor: css("--bg-2") },
      margin: isDoc ? 10 : undefined,
      title: tip(`<b>${esc(n.name)}</b><br>${esc(n.label)}${n.df ? ` · ${n.df} passages · ${n.documents} document(s)` : ""}`),
    };
  }));
  const edges = new vis.DataSet(data.edges.map((e, i) => ({
    id: i, from: e.source, to: e.target, arrows: e.type === "RELATED_TO" ? "to" : "",
    color: { color: e.type === "MENTIONS_DOC" ? "rgba(139,123,255,.25)" : e.type === "RELATED_TO" ? "#ff7eb6" : "rgba(51,209,240,.3)" },
    width: e.type === "CO_OCCURS_WITH" ? 1 + 3 * (e.npmi || 0) : 1, dashes: e.type === "CO_OCCURS_WITH",
    title: tip(e.type === "CO_OCCURS_WITH" ? `Co-occurrence statistique (NPMI ${(e.npmi || 0).toFixed(2)})` : e.type === "RELATED_TO" ? "Relation explicite" : "Mentionné dans le document"),
  })));
  const net = new vis.Network(container, { nodes, edges }, {
    nodes: { scaling: { min: 8, max: 30 } },
    physics: { solver: "barnesHut", barnesHut: { gravitationalConstant: -5200, springLength: 120 }, stabilization: { iterations: 200 } },
    interaction: { hover: true, tooltipDelay: 100 },
  });
  if (onNode) net.on("click", (p) => p.nodes.length && onNode(nodes.get(p.nodes[0])));
  return net;
}

function tip(html) { const d = document.createElement("div"); d.innerHTML = html; return d; }
function wrap(s, n) {
  const words = String(s || "").replace(/_/g, " ").split(/\s+/); const lines = []; let cur = "";
  for (const w of words) { if ((cur + " " + w).trim().length > n && cur) { lines.push(cur); cur = w; } else cur = (cur + " " + w).trim(); }
  if (cur) lines.push(cur);
  return lines.slice(0, 3).join("\n");
}
