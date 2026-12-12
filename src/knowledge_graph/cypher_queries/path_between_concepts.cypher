// Plus court chemin entre deux concepts, limité aux chunks d'un ensemble de documents
MATCH (a) WHERE (a:Concept OR a:Entity) AND toLower(a.name) = toLower($a)
MATCH (b) WHERE (b:Concept OR b:Entity) AND toLower(b.name) = toLower($b)
MATCH p = shortestPath((a)-[:MENTIONS|RELATED_TO|CO_OCCURS_WITH*..6]-(b))
WHERE all(n IN nodes(p) WHERE NOT n:Chunk OR n.document_id IN $allowed_docs)
RETURN [n IN nodes(p) | coalesce(n.name, n.chunk_id)] AS path
