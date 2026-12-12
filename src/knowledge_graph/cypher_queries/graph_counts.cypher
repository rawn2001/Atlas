// Comptes par label et par type de relation (vérification d'import)
CALL { MATCH (n) RETURN labels(n)[0] AS name, count(*) AS n, 'node' AS kind
       UNION ALL MATCH ()-[e]->() RETURN type(e) AS name, count(*) AS n, 'relationship' AS kind }
RETURN kind, name, n ORDER BY kind, name
