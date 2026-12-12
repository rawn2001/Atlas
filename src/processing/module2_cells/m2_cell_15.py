# Extrait VERBATIM de la cellule 112 du notebook (M2 — Cellule 15). Ne pas modifier ici : modifier le notebook puis ré-extraire.
# =====================================================================
# M2 — Cellule 15 : Sélection de la stratégie finale
# =====================================================================
FINAL_STRATEGY_OVERRIDE = "structure_aware"   # [v2] figé : choix du run Kaggle de référence (0,975 vs 0,974),
# indépendant du tokenizer disponible ; seule stratégie qui produit des chunks de tableaux avec en-tête répété
# (requis par M4/M11 pour citer une ligne de tableau). Mettre None pour revenir à la sélection automatique.

def _pct(x, vide=100.0):
    """Valeur en % ; une mesure absente (None/NaN, ex. document d'une seule page) compte comme parfaite."""
    return vide if x is None or pd.isna(x) else float(x)

def score_row(r) -> dict:
    """Critères de qualité normalisés sur [0, 1]. Le nombre de chunks N'EST PAS un critère."""
    hdr = r["lignes_de_tableau_avec_en-tête_%"]
    return {"références": _pct(r["références_sources_%"]) / 100,
            "unités_intactes": _pct(r["unités_intactes_%"]) / 100,
            "frontières": (_pct(r["début_sur_frontière_%"]) + _pct(r["fin_sur_frontière_%"])) / 200,
            "mots_intacts": 1 - _pct(r["coupes_en_milieu_de_mot_%"], 0.0) / 100,
            "tableaux": 1.0 if pd.isna(hdr) else hdr / 100,
            "compatibilité_embedding": 1 - _pct(r[f"%_>_{EMBED_MAX_TOKENS}_tokens_(avec_contexte)"], 0.0) / 100,
            "unicité": 1 - _pct(r["doublons"], 0.0) / max(1, r["chunks"] or 0)}

SCORES = pd.DataFrame([{"stratégie": r["stratégie"], **score_row(r)} for _, r in COMPARISON.iterrows()]).set_index("stratégie")
SCORES["score_moyen"] = SCORES.mean(axis=1).round(3)
hard_ok = COMPARISON.set_index("stratégie").eval("chunks_vides == 0")
SCORES["contraintes_dures_ok"] = hard_ok
display(SCORES.round(3))

eligible = SCORES[SCORES.contraintes_dures_ok]
FINAL_STRATEGY = FINAL_STRATEGY_OVERRIDE or eligible.score_moyen.idxmax()
FINAL_SOURCE = {"fixed_size": CHUNKS_FIXED, "recursive": CHUNKS_RECURSIVE, "structure_aware": CHUNKS_STRUCTURE}[FINAL_STRATEGY]
FINAL_PARAMS = {"CHUNK_SIZE": SA_CHUNK_SIZE, "CHUNK_OVERLAP": SA_OVERLAP, "MIN_CHUNK_SIZE": MIN_CHUNK_SIZE,
                "MAX_CHUNK_SIZE": MAX_CHUNK_SIZE, "TABLE_CHUNK_MAX": min(TABLE_CHUNK_MAX, SA_CHUNK_SIZE),
                "unit": "tokens", "tokenizer": f"{TOK.name} ({TOK.kind})"}

FINAL_CHUNKS = []
for c in FINAL_SOURCE:
    f = dict(c)
    f["strategy_chunk_id"] = c["chunk_id"]
    f["chunk_id"] = f"{c['document_id']}_chunk_{c['chunk_index'] + 1:04d}"
    FINAL_CHUNKS.append(f)
id_map = {c["strategy_chunk_id"]: c["chunk_id"] for c in FINAL_CHUNKS}
for c in FINAL_CHUNKS:
    ov = dict(c["overlap_information"])
    ov["previous_chunk_id"] = id_map.get(ov.get("previous_chunk_id"))
    ov["next_chunk_id"] = id_map.get(ov.get("next_chunk_id"))
    c["overlap_information"] = ov
# Doublons exacts restants : signalés (pas supprimés : même contenu, sources différentes)
seen = {}
for c in FINAL_CHUNKS:
    k = norm_key(c["chunk_text"])
    c["duplicate_of_chunk_id"] = seen.get(k)
    seen.setdefault(k, c["chunk_id"])

best, second = SCORES.score_moyen.sort_values(ascending=False).index[:2]
print(f"Stratégie finale : {FINAL_STRATEGY}" + (" (forcée)" if FINAL_STRATEGY_OVERRIDE else ""))
print(f"Justification : score moyen {SCORES.loc[FINAL_STRATEGY, 'score_moyen']} contre {SCORES.loc[second if FINAL_STRATEGY == best else best, 'score_moyen']} "
      f"pour la suivante. Critères : références des sources, pages/diapositives/sections non coupées, frontières de phrases et paragraphes, mots intacts, "
      f"en-têtes de tableaux, compatibilité avec la limite de {EMBED_MAX_TOKENS} tokens, unicité. Le nombre de chunks n'intervient pas.")
print(f"Paramètres : {FINAL_PARAMS}")
print(f"{len(FINAL_CHUNKS)} chunks finaux | types : {dict(Counter(c['content_type'] for c in FINAL_CHUNKS))} | "
      f"langues : {dict(Counter(c['detected_language'] for c in FINAL_CHUNKS))}")