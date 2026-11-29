// The money query: a token ledger no vector store can produce.
MATCH (q:Query)-[e:EXCLUDED]->(:Card)
RETURN q.ts AS at, e.reason AS reason, count(*) AS n
ORDER BY at, reason
