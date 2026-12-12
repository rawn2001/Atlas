// Structure d'un document : sections / pages / diapositives et chunks
MATCH (d:Document {document_id: $doc})-[:HAS_SECTION|HAS_PAGE|HAS_SLIDE]->(u)-[:CONTAINS]->(c:Chunk)
RETURN labels(u)[0] AS unit, coalesce(u.title, toString(u.number)) AS name, collect(c.chunk_id) AS chunks
