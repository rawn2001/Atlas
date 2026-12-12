// Concepts communs à deux documents
MATCH (c1:Chunk {document_id: $doc_a})-[:MENTIONS]->(k)<-[:MENTIONS]-(c2:Chunk {document_id: $doc_b})
RETURN k.name AS concept, count(*) AS weight ORDER BY weight DESC LIMIT 30
