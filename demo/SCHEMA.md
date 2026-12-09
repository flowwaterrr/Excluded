# Port contract

Anything not in this file is out of scope for v1. If it needs a new label, the schema is wrong.

## Store

One `.rl` file, directory mode: `store/memory.rl/`. Committed to the repo. `relate --database store/memory.rl --read-only`.

## 6 labels

| label | props | source |
|---|---|---|
| `Turn` | `id, role, ts, text` | `conversation_history` |
| `Card` | `id, text, first_sentence, status, ts, kind, access` | `memories` (status: `active` \| `superseded` \| `retracted` \| `locked` \| `demoted`; `kind`: `fact` \| `summary`) |
| `Entity` | `id, name, kind` | `person` \| `animal` \| `place` \| `org` |
| `Query` | `id, ts, raw, keywords, budget_chars` | new. a query is not a memory, so no upstream table holds one |
| `Metric` | `id, ts, injected, excluded, chars, tokens` | new. one row per Query, written after injection |
| `Gap` | `id, question, ts, reason` | new. one row per query that reached no card |

## 8 edges

```
(:Card)-[:FROM]->(:Turn)
(:Card)-[:MENTIONS]->(:Entity)
(:Card)-[:SUPERSEDED_BY]->(:Card)
(:Card)-[:SUMMARIZES]->(:Card)
(:Query)-[:INJECTED {rank, score, source}]->(:Card)
(:Query)-[:EXCLUDED {reason}]->(:Card)
(:Query)-[:PULLED {rank}]->(:Card)
(:Query)-[:UNANSWERED]->(:Gap)
```

`(:Query)-[:EXCLUDED]->(:Card)` is the only reason this project exists. Everything else is a port.

`INJECTED` means the card entered the prompt. `PULLED` means the detail was actually
opened. Only `PULLED` increments `Card.access` — a card shown nine times and never
opened still has `access: 0`.

## 11 exclusion reasons

Nine adapted from an earlier prototype of this author's, plus `stale_citation` from this repo's
card/turn split, plus `retracted` for a card that was never true. One `if` each.

| reason | where it comes from |
|---|---|
| `below_similarity` | `SEMANTIC_MIN_SIM` 0.55 |
| `no_keyword_hit` | `score_rows` returns nothing |
| `self_echo` | `_is_self_echo` |
| `in_window` | already in the 20-turn window |
| `duplicate` | `_dedupe` |
| `over_budget` | `HINT_CHARS` 240 / 8 sentences |
| `no_user_lines` | `format_hint` drops the whole block |
| `superseded` | `memory_supersede` |
| `locked_by_user` | `classify()` gate order 2: the question names that card's entity |
| `stale_citation` | card text no longer inside source Turn text |
| `retracted` | `Card.status = 'retracted'`: the value was never true |

A `locked` card is injected only when the question names the entity the card is
about; that word list lives in `classify()`, not in the store. There is no
per-card privacy attribute — `locked_by_user` is null on every card, and adding a
field that nothing reads would be a second path that never runs.

## 3 queries

Recall. Two legs in one statement, fused, scored, then budget cut. This is
`queries/recall.cypher`, verbatim.

```cypher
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
       c.status AS status, kw, kw_norm, sim, score, rel
ORDER BY score DESC
LIMIT $budget
```

The shipped corpus only reaches one ring; the two-ring branch is proved on a
four-card graph built for it (`tests/test_invariants.py`).

There is **no `WHERE` on `score` or `rel`**. BM25 is unbounded and the 96-dim char-trigram cosine
sits in ~0.42–0.71 for any two sentences, so `kw` is divided by this round's max
before it meets `sim`. Both gates (`rel < 0.35`, then `rel >= median + 0.07` or
`kw_norm >= 0.5` or score-rank ≤ 10) live in `classify()` in `run.py`, not in
this query — a card that fails them still needs an `EXCLUDED` edge, and a
`WHERE` clause would silently delete it from the ledger.

The port must write every candidate as either `INJECTED` or `EXCLUDED`. A card that is neither is a bug, and the test asserts it: `injected + excluded = candidates`.

Money query. This is the demo.

```cypher
MATCH (q:Query)-[e:EXCLUDED]->(:Card)
RETURN q.ts AS at, e.reason AS reason, count(*) AS n
ORDER BY at, reason
```

That is a token ledger that no vector store can produce.

Audit. Two hops.

```cypher
MATCH (c:Card {id: $id})-[:FROM]->(t:Turn)
RETURN c.text, t.text, t.ts, c.access
```

## Token meter

Count characters of what actually enters the prompt, then divide by 3.6 for English. Write the number to `Metric.chars` on the same turn.

Do not count candidates, tokens saved, or anything you did not assemble.

`meter` prints the nine-session timeline for one fixed question, one row per
session, `as_of` that session's last turn:

```
date         candidates injected pulled full_chars  chars
2026-09-08            4        1      0        209     83
...
2026-10-29           24        3      0       1045    153
```

- `full_chars` — sum of `text` over every Card existing at that date. The
  denominator: what a "just put it all in the prompt" agent would carry.
- `chars` — the assembled hint for that date, `HINT_HEADER` and newlines
  included. Never above `HINT_CHARS` (240).
- `injected` / `pulled` — `INJECTED` edges that day, and `PULLED` edges that
  day. Shown is not pulled; only a pull moves `Card.access`.

Then one consolidation line: the hint assembled at the last date (153 chars)
versus the same question answered by the single summary line covering those
members (86 chars).

```bash
python run.py meter
```

## How the edges were made

`FROM` and `SUMMARIZES` come from a hand-written map of turn ids in
`seed/load.py`; `MENTIONS` from a fixed entity list; `SUPERSEDED_BY` for two
pairs, and `c007 → c022` at runtime from `supersede`. Deciding that a turn
asserts something durable is a judgement, not a parse: simple string matching
cannot do it. Doing it properly means running a coreference-resolution model,
which brings a key and a network call — exactly what this project deliberately
does not do.

## Cut

No decay engine, no organizer, no health, no MCP server, no embeddings model
in-process, no cron. Retraction and the unanswered list are in: `retract` sets
`Card.status` and writes the ledger row, `recall` writes a `Gap` when nothing
reaches the prompt. The hash vector for the `VECTOR INDEX` is 30 lines in `tools/hashvec.py` and needs no API key.

`shortcut: 11 exclusion reasons, fixed set; add one only when the card/turn contract changes`

`Gap` is narrow on purpose: it fires only when **no** card reaches the prompt.
On the 25-card store that means a question with no lexical hit at all
(`sparrow`). A question the corpus cannot answer still injects six cards when
its words appear somewhere — `what is the airline refund policy on mars` puts
`rel` 0.75 on its top card, higher than `who is dana` at 0.68 — so no threshold
separates "found the wrong thing" from "found the right thing". Recording a
question we could not answer is not the same as knowing which questions we
cannot answer; `0/5` in `docs/CORPUS.md` is the price of that difference.
