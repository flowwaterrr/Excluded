# Port contract

Anything not in this file is out of scope for v1. If it needs a new label, the schema is wrong.

## Store

One `.rl` file: `store/memory.rl`. Committed to the repo.
`relate --database store/memory.rl --read-only`.

A directory named `memory.rl` is rejected by the package — one file is the only
bundle it opens at that path.

## 6 labels

| label | props | source |
|---|---|---|
| `Turn` | `id, role, ts, text` | the conversation, 52 turns |
| `Card` | `id, text, first_sentence, status, ts, kind, access, aspect` | `status`: `active` \| `superseded` \| `retracted` \| `locked` \| `demoted`; `kind`: `fact` \| `summary`; `aspect`: a declared field or null |
| `Entity` | `id, name, kind` | `person` \| `animal` \| `place` \| `org` |
| `Query` | `id, ts, raw, keywords, budget_chars` | a query is not a memory, so no upstream table holds one |
| `Metric` | `id, ts, injected, excluded, chars, tokens` | one row per Query, written after injection |
| `Gap` | `id, question, ts, reason` | one row per query the store could not answer |

## 8 edges

```
(:Card)-[:FROM]->(:Turn)
(:Card)-[:MENTIONS]->(:Entity)
(:Card)-[:SUPERSEDED_BY {since}]->(:Card)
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

`since` is the instant the successor took over. It is what makes a replay of an
earlier date see the old value instead of the correction.

`INJECTED.source` is `aspect` when a lookup put the card there, `both` when the
two similarity legs agreed, `vector` when only the vector leg found it.

## 15 exclusion reasons

Ten of them are the gates that never read `Card.aspect`; `stale_citation` comes
from this repo's card/turn split; four read the declaration — `older_same_aspect`,
`aspect_mismatch`, `aspect_never_recorded`, `no_vocabulary_overlap`. One `if`
each, in the order `classify()` checks them.

| reason | where it comes from |
|---|---|
| `retracted` | `Card.status = 'retracted'`: the value was never true |
| `superseded` | `SUPERSEDED_BY` with a `since` at or before the query clock |
| `locked_by_user` | gate order 2: the question does not name that card's entity |
| `self_echo` | the question is a prefix of the card |
| `in_window` | already in the 20-turn window, unless the question asks that field |
| `older_same_aspect` | a later card states the same single-valued field |
| `stale_citation` | card text no longer inside its source Turn text |
| `aspect_mismatch` | the store knows the asked field; this card states another |
| `below_similarity` | `rel < 0.35`, or not above `median + 0.07` / `kw_norm >= 0.5` / rank <= 10 |
| `no_keyword_hit` | the BM25 leg returned nothing for this card |
| `duplicate` | same first sentence as a card already kept |
| `over_budget` | `HINT_CHARS` 240 / 8 sentences |
| `no_user_lines` | `format_hint` drops the whole block |
| `aspect_never_recorded` | the question names a declared field and no card states it |
| `no_vocabulary_overlap` | no content word of the question appears in any card |

The last two are the only reasons that produce an empty prompt on purpose: they
are written to `Gap`, so "I don't know" is a row, not an absence. They are the
question's verdict, not a substitute for the candidate's: a retracted card is
still `retracted`, and a card the user locked is still `locked_by_user`, even in
a round that answers nothing. A question with no content word at all ("how was
it?") lands here too — there is nothing to look up.

A `locked` card is injected only when the question names the entity the card is
about; that word list lives in `classify()`, not in the store. There is no
per-card privacy attribute — `locked_by_user` is null on every card, and adding a
field that nothing reads would be a second path that never runs.

## The aspect declaration

`tools/aspects.py` names 24 fields the store promises to cover (`pet.age`,
`home.rent`, `job.interview.date`, `sister.visit.duration`, ...). Each fact card
declares one. Three consequences, and they are the whole difference between
ranking and answering:

1. **A declared field with one current card is a lookup**, not a score: the card
   is pinned to the top of the prompt and `INJECTED {source: 'aspect'}` says so.
2. **A declared field with no card is a `Gap`** (`aspect_never_recorded`).
3. **A card stating another field is dropped with a name** (`aspect_mismatch`),
   even when it has the highest text score in the round. On `how old is pepper`,
   `c007` scores 1.15 and `c004` scores 0.22; `c007` is dropped because it states
   `pet.health`, and the question asks `pet.age`.

A store with no aspect on any card is open-world: the layer is off and the two
similarity legs answer alone. That is the 400-turn corpus, and its 0/5 is the
price of not declaring 199 free-text cards after the fact.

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
       c.status AS status, c.aspect AS aspect, kw, kw_norm, sim, score, rel,
       coalesce($hop[c.id], 0.0) AS hop
ORDER BY score DESC
LIMIT $budget
```

There is **no `WHERE` on `score` or `rel`**. BM25 is unbounded and the 96-dim char-trigram cosine
sits in ~0.42-0.71 for any two sentences, so `kw` is divided by this round's max
before it meets `sim`. Both similarity gates (`rel < 0.35`, then `rel >= median + 0.07`
or `kw_norm >= 0.5` or score-rank <= 10) live in `classify()` in `run.py`, not in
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

Count what actually enters the prompt and write both numbers to `Metric` on the same turn: `chars` is `len(hint)`, `tokens` is that same string through tiktoken (`cl100k_base`, `o200k_base`, `p50k_base`). No chars/3.6 estimate — a character count is not a token count, and the ratio moves with the wording.

Do not count candidates, tokens saved, or anything you did not assemble.

`meter` prints the nine-session timeline for one fixed question, one row per
session, `as_of` that session's last turn. `injected` is `INJECTED` edges that
day; `pulled` is `PULLED` edges; `full_chars` is every card that existed;
`chars` is the assembled hint.

Then one consolidation line: the hint assembled at the last date versus the same
question answered by the single summary line covering those members.

## How the edges were made

`FROM` and `SUMMARIZES` come from a hand-written map of turn ids in
`seed/load.py`; `MENTIONS` from a fixed entity list; `SUPERSEDED_BY` for two
pairs with a `since`, and `c007 -> c022` at runtime from `supersede`. Deciding
that a turn asserts something durable is a judgement, not a parse: simple string
matching cannot do it. Doing it properly means running a coreference-resolution
model, which brings a key and a network call — exactly what this project
deliberately does not do.

`run.py remember` is the same decision made by a person at the keyboard: it
writes the Turn, the Card, `FROM`, `MENTIONS`, the aspect, and — when the new
card states a field one card already holds — the `SUPERSEDED_BY {since}`.

## Cut

No decay engine, no organizer, no health, no MCP server, no embeddings model
in-process, no cron. `retract` sets `Card.status` and writes the ledger row,
`recall` writes a `Gap` when the store cannot answer. The hash vector for the
`VECTOR INDEX` is 27 lines in `tools/hashvec.py` and needs no API key.
