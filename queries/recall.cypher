// Lexical + hashed-char-vector legs, fused in one statement.
// kw is BM25 (unbounded), so this query normalises it by the max kw in this round.
// No WHERE floor here: every SEARCH hit must reach classify() to earn an edge.
// The split is 0.20/0.80 because the vector leg is 96 dims of hashed character
// trigrams, not an embedding: unrelated sentences score ~0.42, a self-match 1.00.
// Measured on the 400-turn corpus; see README "How the score is computed".
CALL {
  MATCH (c:Card) WHERE c.ts <= $now
  SEARCH c IN (FULLTEXT INDEX card_text FOR $q LIMIT 40) SCORE AS kw
  RETURN c, kw, 0.0 AS sim
  UNION
  MATCH (c:Card) WHERE c.ts <= $now
  SEARCH c IN (VECTOR INDEX card_vec FOR $v LIMIT 40) SCORE AS sim
  RETURN c, 0.0 AS kw, sim
}
WITH c, max(kw) AS kw, max(sim) AS sim
WITH collect({c: c, kw: kw, sim: sim}) AS rows, max(kw) AS mkw
UNWIND rows AS r
WITH r.c AS c, r.kw AS kw, r.sim AS sim,
     CASE WHEN mkw > 0 THEN r.kw / mkw ELSE 0.0 END AS kw_norm
WITH c, kw, sim, kw_norm,
     0.20 * sim
     + 0.80 * kw_norm
     + 0.15 * (CASE WHEN c.status = 'active' THEN 1.0
                   WHEN c.status = 'retracted' THEN 0.0 ELSE 0.4 END)
     + 0.06 * coalesce($fresh[c.id], 0.0)
     + 0.05 * coalesce($hop[c.id], 0.0) AS score,
     0.2 * sim + 0.8 * kw_norm AS rel
RETURN c.id AS id, c.text AS text, c.first_sentence AS first_sentence,
       c.status AS status, c.aspect AS aspect, kw, kw_norm, sim, score, rel,
       coalesce($hop[c.id], 0.0) AS hop
ORDER BY score DESC
LIMIT $budget
