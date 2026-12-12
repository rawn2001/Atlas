// Concepts reliés (relations explicites puis co-occurrences statistiques)
MATCH (k) WHERE (k:Concept OR k:Entity) AND toLower(k.name) = toLower($name)
MATCH (k)-[r:RELATED_TO|CO_OCCURS_WITH]-(o)
RETURN o.name AS concept, type(r) AS relation, r.relation AS subtype, r.npmi AS npmi, r.evidence_chunk AS evidence
ORDER BY relation DESC, npmi DESC LIMIT 25
