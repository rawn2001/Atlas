// Documents mentionnant un concept (par nom ou alias), avec nombre de chunks
MATCH (k) WHERE (k:Concept OR k:Entity) AND (toLower(k.name) = toLower($name) OR toLower($name) IN [a IN k.aliases | toLower(a)])
MATCH (c:Chunk)-[:MENTIONS]->(k)<-[:MENTIONS]-(:Chunk)
WITH k, c MATCH (d:Document {document_id: c.document_id})
RETURN d.document_id AS document_id, d.title AS title, count(DISTINCT c) AS chunks ORDER BY chunks DESC
