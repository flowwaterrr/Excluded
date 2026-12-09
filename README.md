# relate-memory

A graph-shaped token ledger for old-chat recall: every candidate is either
injected into the prompt or excluded with a reason, and the ledger survives a
restart.

```mermaid
graph LR
  T[Turn] -->|FROM| C[Card]
  C -->|MENTIONS| E[Entity]
  C -->|SUPERSEDED_BY| C2[Card]
  C -->|SUMMARIZES| C3[Card]
  Q[Query] -->|INJECTED| C
  Q -->|EXCLUDED reason| C
  Q -->|PULLED| C
  Q -->|UNANSWERED| G[Gap]
```

读法：一次 `recall` 产生一个 `Query`，它对每个候选卡写一条 `INJECTED` 或
`EXCLUDED {reason}`——**这条边是这个项目存在的理由**，也是相似度搜索给不出的表。
`SUPERSEDED_BY` 和 `retracted` 是记忆的两条退场路径，`Gap` 记下答不上的问题。

**8/12 tuning · 5/8 validation (strict) · 6/8 must_not · on 400 turns the prompt is 256 of 4084 tokens (93.7% saved, of which 200 is the 20-turn window alone) · 18/30 questions still retrieve their evidence, on the set the split was tuned on · six exclusion reasons fire in the shipped store, eleven in code**

## One card, two questions, one edge

`c011` — *interview at halcyon on the 14th* — is the **top-scoring card for two
different questions**, and the same status removes it both times:

| question | `c011` rel | what happens next |
|---|---:|---|
| what day is the halcyon interview | 0.957 | `status = superseded` removes it; `c016` ranks in on its own keywords and says **the 21st** |
| what is the airline refund policy on mars | 0.929 | `status = superseded` removes it; the edge has no applicable successor, and six unrelated cards take its place |

A text score cannot separate 0.957 from 0.929 — both are "this card is about the
question", and both are wrong for a different reason. The status removes it in
both cases; in the first the successor it points at is the right answer, in the
second there is no successor that applies.

**The status excludes the old card; the edge names its successor.** `recall()`
does not traverse `SUPERSEDED_BY` — the edge is read by `probe P1`/`P2` and by
the ledger view in `eval.py` §8. Following it inside recall would need an
applicability check, or it injects an irrelevant successor (the Mars row above is
that failure). What this repo records is not that the ranking is good, but that
every ranking decision, including the wrong ones, is written down where you can
check it.


191 is the whole prompt — the last 20 turns plus the assembled hint. The memory
layer alone is 36 of those 459 tokens (7.8%) — 92.2% smaller than the raw turns
it replaces — quoted as the memory layer and never as the prompt.

The 459 → 191 pair is the 52-turn demo. At 400 turns the prompt is 256, and the
split inside it is the point: 200 is the same 20-turn window and 56 is the memory
layer. The window stops growing while the history does not, so the memory layer
goes 4084 → 56 (98.6% smaller) and the prompt goes 4084 → 256 (93.7%). The larger
number is the prompt; the memory layer is quoted on its own and never as the
prompt.

The two question counts are different sets, and both are in the repo: the twelve
were the tuning set the gates were built against, the eight were written down
before they were first run and then used as validation when the split was chosen
(`eval/heldout.json`).
`python eval.py` regenerates every number below and writes `docs/EVIDENCE.md`.

## Use case

A companion agent runs on a fixed context budget against a long history. When it
answers, the person talking to it has one question no vector store can answer:
*why did that memory surface, and why didn't the other one?*

This repo answers it as a graph. A recall writes one `Query` node, one
`INJECTED` or `EXCLUDED {reason}` edge **per candidate**, and one `Metric`.
`ledger` is then a `GROUP BY reason` over a real conversation — the one table a
similarity search cannot produce, because a similarity search never records what
it dropped.

The relationships that matter: a card came `FROM` a turn (so its wording can be
re-checked), a card `MENTIONS` an entity (so a name in the question can pull
neighbours), a card was `SUPERSEDED_BY` a later one (so a corrected fact loses),
and a summary `SUMMARIZES` its members (so nine cards can be one line).

## How it uses Relate

- **Mode:** single file — `store/memory.rl`, committed to this repo.
- **Why:** a judge can inspect the graph without running anything, and a single
  file is the only bundle Relate v1.4.0 accepts at a path named `memory.rl` (a
  directory of that name is rejected).
- **What the graph models:** six labels and eight edges.

| label | props |
|---|---|
| `Turn` | `id, role, ts, text` — the raw conversation, 52 turns |
| `Card` | `id, text, first_sentence, status, ts, kind, access` — 22 durable facts + 3 summaries |
| `Entity` | `id, name, kind` — people, animals, places, orgs |
| `Query` | `id, ts, raw, keywords, budget_chars` |
| `Metric` | `id, ts, injected, excluded, chars, tokens` |
| `Gap` | `id, question, ts, reason` — one row per query that reached no card |

```
(:Card)-[:FROM]->(:Turn)                    (:Card)-[:MENTIONS]->(:Entity)
(:Card)-[:SUPERSEDED_BY]->(:Card)           (:Card)-[:SUMMARIZES]->(:Card)
(:Query)-[:INJECTED {rank, score, source}]->(:Card)
(:Query)-[:EXCLUDED {reason}]->(:Card)      (:Query)-[:PULLED {rank}]->(:Card)
(:Query)-[:UNANSWERED]->(:Gap)
```

`INJECTED` means the card entered the prompt. `PULLED` means its detail was
actually opened, and only a pull increments `Card.access` — a card shown nine
times and never opened still has `access: 0`.

## Setup and run

No Docker, no API key. One network call, once: `tiktoken` downloads its vocabulary
on first use. Pre-warm it offline with
`python -c "import tiktoken; tiktoken.get_encoding('o200k_base')"` — after that
nothing in this repo touches the network. Python 3.9+.

Five commands write to the store — `recall`, `supersede`, `retract`, `probe P7` and
`whatif`
(`recall` writes even without `--pull`: it records the `INJECTED` / `EXCLUDED`
edges). Run them on a copy, never on the committed one:

```bash
cp store/memory.rl /tmp/try.rl
```

```bash
curl -sSfL https://relatedb.ai/install.sh | bash   # the CLI
python3 -m venv .venv && . .venv/bin/activate      # optional, keeps pytest local
pip install -e .                                   # run.py, eval.py, tools/, pytest, tiktoken
python run.py recall "what day is the halcyon interview" --store /tmp/try.rl
python run.py ledger
python eval.py                                     # rewrites docs/EVIDENCE.md
pytest -q
```

To rebuild the store from the seed dialogue, run `python seed/load.py`. It rewrites
the committed store and changes its hash — do not run it before checking the hash.

The CLI and the wheel install separately: `import relate` fails with the binary
alone. `pyproject.toml` declares `relate-db`, `pytest` and `tiktoken`; token
counts come from `tiktoken` (`o200k_base`, `cl100k_base`), never from a
`chars/3.6` estimate.

`install.sh` resolves the newest CLI release, while `pyproject.toml` pins the
wheel to 1.4.0, so the two can drift apart. Check the pair before trusting any
number here:

```bash
relate --version
python -c "import relate; print(relate.__version__)"
```

A newer CLI is fine — it reads the store this repo ships. A newer **package** is
not: it writes a snapshot the older CLI cannot open (`unsupported snapshot
version 9`). Every number in `docs/EVIDENCE.md` was produced by CLI 1.4.0 +
package 1.4.0, and `python eval.py` says so in plain words instead of failing
with a `KeyError` when the pair is the other way round. Do not upgrade the
package to chase a newer CLI before the submission — `pip install -e .` keeps the
pinned version.


`seed/dialogue.json` is the only copy of the corpus: 52 turns across nine
sessions. `load.py` derives 22 durable Cards, 3 summary Cards and 8 Entities,
and writes `FROM` / `MENTIONS` / `SUPERSEDED_BY` / `SUMMARIZES`. A Turn becomes a
Card only when it asserts a fact, event or instruction — not a bare
acknowledgement. `Card.text` is a verbatim slice of its source `Turn.text`, and
both SEARCH legs filter `c.ts <= $now`.

The seed ships the initial graph. Two kinds of relation are written at runtime:
`recall` writes the `INJECTED` / `EXCLUDED` edges for every candidate of every
query (plus the `Query` and `Metric` rows), `supersede` writes one
`SUPERSEDED_BY` edge and the status that goes with it, and `retract` writes a
`retracted` status and an `EXCLUDED {reason: 'retracted'}` row with no successor. `c007 → c022` is
deliberately left out of the seed, so `python run.py supersede c007 c022 --store /tmp/try.rl` creates
it live and it survives a restart.

## Where the data lives

`store/memory.rl` — one file, 147 KB, committed. `python seed/load.py` rebuilds it
from `seed/dialogue.json`; `recall`, `supersede`, `retract`, `probe P7` and `whatif`
are the five commands that write to it; the first three write new nodes and edges,
`whatif` restores the status but rewrites pages. A rebuilt
store is not byte-identical to the committed one — internal ids and page layout
differ — but the graph it holds is the same: same node counts, same edges, same
answers. `python eval.py` prints the hash of whichever store it read.

## What it does

```bash
relate --database store/memory.rl --read-only "MATCH (n) RETURN count(n) AS n"
python run.py recall "what day is the halcyon interview" --store /tmp/try.rl
python run.py recall "who is dana" --pull c013 --store /tmp/try.rl   # shown vs pulled
python run.py ledger
python run.py probe P1          # P1..P7
python run.py probe P7 --store /tmp/try.rl          # writes: opens one card, access 0 -> 1
python run.py whatif c005 --store /tmp/try.rl       # flips one status, prints before -> after, restores
python run.py audit c011
python run.py meter
python run.py tokens            # four assemblies, two encodings
python run.py supersede c007 c022 --store /tmp/try.rl
python run.py retract c008 "the model number was never right" --store /tmp/try.rl
python run.py gaps --store /tmp/try.rl
python eval.py                  # -> docs/EVIDENCE.md
```

`recall` prints the candidate count, the injected Cards, and the excluded Cards
with one of the eleven fixed reasons. Before writing an `INJECTED` edge it re-reads
the source `Turn` and rejects a card whose text is no longer inside it as
`stale_citation`. `injected + excluded == candidates` is a test, not a promise:
the candidate set is the union of both SEARCH legs and the Cypher has no
`WHERE score >= floor`, so a card that fails a gate still earns its edge.

`--pull <card_id>` adds a second, narrower edge. Pulling something you were never
shown prints `pulled: none (c016 was not shown)` and writes nothing.

`seed/load.py` also persists nine recalls — one per session, `as_of` that
session's last turn — so a fresh clone already has nine `Query` rows, nine
`Metric` rows and their `EXCLUDED` edges. Nothing in the dialogue opens a detail,
so no `PULLED` edge exists and every `Card.access` starts at 0.

`probe P1` prints `baseline: the 14th` and `graph: the 21st`; the baseline is
`rank()`'s top hit, the graph answer follows `SUPERSEDED_BY`. If the two ever
agree, the edge is missing. P3/P4/P5 use a fixed week-8 probe clock
(`2026-11-08T20:32:00+08:00`). `probe P6` asks a September-only question twice —
once against a copy with the summaries deleted, once against the store.

`probe P7` is the only probe that writes. It runs the halcyon recall, opens one
card for real, then reads the counter back:

```
P7  what day is the halcyon interview  (pull s02)
before: shown 4 / pulled 0, s02 access 0
after:  shown 4 / pulled 1, s02 access 1
```

Four cards were shown before and after; the only thing that changed is one
`PULLED` edge and one counter. Run it twice and `access` goes to 2 — a pull is an
event, not a flag.

`whatif <card_id>` flips one status to `superseded`, re-runs P1–P5, prints the
five answers as `before -> after`, and restores the status in a `finally` with an
assertion that it really went back. On `c005` only P2 moves (`jasmine -> oolong`).

## Look at it

```bash
python serve.py          # then open http://127.0.0.1:8000/
```

One question, and the page shows what went into the prompt and what was
dropped, grouped by the reason recorded on the `EXCLUDED` edge. It is the
same `recall()` the CLI runs — the page is a window on the ledger, not a
second implementation. The page calls `/api/ask`, which is `write=False`: opening
it never changes the store. To see a query in the ledger, run `recall` on a copy.

## How the score is computed

`SEARCH ... FULLTEXT SCORE` is BM25 (unbounded); `SEARCH ... VECTOR SCORE` is
cosine over `tools/hashvec.py`, which is 96 dimensions of hashed character
trigrams — lexical-fuzzy, not semantic. On the 400-turn corpus that cosine sits
in **0.42–0.71 for every pair of English sentences** and 1.00 only for a
self-match, so the leg carries a near-constant 0.29 into every `rel` and its
variance is noise. It gets 0.2, and 0.8 goes to the leg that discriminates. That
split is measured, not picked — see `docs/EVIDENCE.md` §8 and the comment at the
top of `queries/recall.cypher`. The query normalises `kw` by this round's max
`kw` before it meets `sim`:

```
rel   = 0.2 * sim + 0.8 * kw_norm              # gates only
score = 0.20 * sim + 0.80 * kw_norm
        + 0.15 * importance
        + 0.06 * recency
        + 0.05 * hop                            # ordering only
```

- `importance`: 1.0 for `active`, 0.4 otherwise. No new field.
- `recency`: `clamp(1 - days_since_turn / 60, 0, 1)`, from `Turn.ts`. Recency may
  reorder, never delete: there is no age cutoff.
- `hop`: 1.0 direct, 0.7 one hop through `MENTIONS`, 0.4 two hops.
- A fifth term (`hot`, 0.02) is deliberately not used: `access` is written, not
  scored.

Gates live in Python so below-floor cards still earn `EXCLUDED` edges:

1. `rel < 0.35` → `below_similarity`.
2. Keep only if `rel >= median(rel) + 0.07`, or `kw_norm >= 0.5`, or
   score-rank <= 10; otherwise `below_similarity`.

The 0.35 was calibrated for real embeddings; on this 96-dim hashed char-ngram
vector it barely bites. Gate 2 does the work. Neither is tuned per question.

## What memory systems get wrong

Five ways an agent that remembers too much goes wrong, and which of them this
repo answers:

1. **It keeps no record of what it dropped.** A similarity search returns the top
   k and forgets the rest; ask why a memory did not surface and there is nothing
   to read. **Answered:** every candidate gets an `INJECTED` or
   `EXCLUDED {reason}` edge, and `ledger` groups them.
2. **A paraphrase reads as a new memory.** Nothing bridges "how old is the dog"
   to "he's 9". **Not answered** — see `Not covered yet`.
3. **A corrected fact keeps winning.** The old sentence still scores well, so it
   keeps surfacing. **Answered:** `SUPERSEDED_BY` plus a status, and `probe P1`
   prints both answers side by side.
4. **Being shown counts as being remembered.** Every memory that entered the
   prompt looks used, so nothing ever decays honestly. **Answered:** `INJECTED`
   and `PULLED` are separate edges, and only a pull moves `Card.access`.
5. **It cannot say "I don't know" once the store grows.** **Not answered:**
   0/5 on the second corpus, `docs/CORPUS.md`.

## What this uses

- **Product:** Relate v1.4.0 — an embedded graph database, Apache 2.0 binary.
  One `.rl` file per store, Cypher through the `relate` CLI and the `relate-db`
  Python wheel, `FULLTEXT` and `VECTOR` indexes, no server and no account.
- **Third-party:** `tiktoken` for real token counts, `pytest` for the tests.
  Nothing else: no LLM API, no embedding service, no network call after the
  one-time vocabulary download.
- **AI:** both corpora are synthetic — written, not captured from a real
  conversation; the second one is in the author's own speaking style, with the
  assistant side kept only as context. The code was written with an AI coding
  assistant (WorkBuddy AI) and reviewed by hand; every number in this README is
  printed by `python eval.py` or `python eval/corpus_eval.py`.

## Evidence

Three sets, two commands. The first two come from `python eval.py` and land in
`docs/EVIDENCE.md`; the third from `python eval/corpus_eval.py` into
`docs/CORPUS.md`:

- **tuning set (12)** — built while the gates were tuned: **8/12**.
- **validation set (8)** — `eval/heldout.json`, sha256 `2e448e13…`, added in commit
  `b2d9877` and never edited since (`git log --follow` returns one commit):
  **5/8** strict, **6/8** under the must_not contract. It is a validation set,
  not a test set: the 0.20/0.80 split was chosen while these eight numbers were
  visible, so treat 5/8 as an upper bound rather than an independent result.
- **second corpus (30)** — 400 turns, 199 cards, written from the author's own
  speaking style; the cards are user side only — assistant replies stay in the
  store as context but never become one. The 0.20/0.80 split in
  `queries/recall.cypher` was chosen after measuring on this corpus, so **18/30 is
  a tuning number, not a held-out one**; the token table below is unaffected,
  because tokens do not depend on the split.
  **18/30** evidence, **0/5** on the five questions whose answer the corpus never
  states. That zero is the finding, not a number left to fix: `docs/CORPUS.md`
  measures seven gates against it — thresholds, coverage, distribution shape, a
  real IDF vector — and all seven fail, because the five differ from the
  answerable ones in meaning, not in words. It has
  one edge type — 199 `FROM` edges, no entities, no summaries, no supersedes —
  so it measures the two retrieval legs, not the graph.
  `python eval/corpus_eval.py` rebuilds the store and writes `docs/CORPUS.md`.

Every miss carries the exact `EXCLUDED` reason for the card that should have
answered, and every question's candidates are fully accounted for. The three
misses on the validation set are honest: the sister card that answers a different
question about the same person (`c013` is locked and opens only when the question
names her; this question does, and the card is still the wrong answer), a question
whose answer is not in the corpus at all, and one lexical miss
(`below_similarity`). Superseding `c007` at runtime no longer moves the set — the
keyword leg already keeps that card out, which is the gate working and the demo
losing its illustration. `c007 → c022` is still exercised by `probe P1` and by
§6's ablation, where deleting the edge makes the probe fail loudly.

`docs/EVIDENCE.md` also carries the four token assemblies, a cross-process
write/read with both file hashes, P1–P7 verbatim, an ablation of the
`c005 → c021` relation, and a `Not covered yet` section that names what does not
work. §8 is a five-row edge-followed demonstration, not a benchmark: with the
0.20/0.80 split neither the `status` term nor the `hop` term moves any of the
four published numbers, and `probe P1` keeps its 14th → 21st contrast with
either term zeroed — the contrast comes from `SUPERSEDED_BY`, not from the
ranking. The table shows what the graph does that the ranker does not.

## Measured numbers

Nine-session timeline for the halcyon question (same output from `ledger` and
`meter`):

| date | candidates | injected | pulled | full_chars | chars |
|---|---:|---:|---:|---:|---:|
| 2026-09-08 | 4 | 1 | 0 | 209 | 83 |
| 2026-09-11 | 6 | 2 | 0 | 333 | 121 |
| 2026-09-19 | 10 | 3 | 0 | 473 | 157 |
| 2026-09-27 | 12 | 0 | 0 | 548 | 0 |
| 2026-10-03 | 16 | 0 | 0 | 740 | 0 |
| 2026-10-12 | 18 | 0 | 0 | 807 | 0 |
| 2026-10-21 | 22 | 2 | 0 | 956 | 104 |
| 2026-10-25 | 24 | 2 | 0 | 1045 | 104 |
| 2026-10-29 | 24 | 3 | 0 | 1045 | 153 |

`full_chars` is the sum of `text` over the Cards existing at that date; `chars` is
the assembled hint, header included. The hint stays under 240 while `full_chars`
grows from 209 to 1045: on 2026-10-29, 1045 chars exist and 153 enter the prompt.

`pulled` is 0 on every row. That is the seed's honest state: nothing in the
dialogue opens a detail. The column moves when you run `probe P7`, on its own
query at the probe clock, so the nine historical rows stay 0.

`meter` ends with the consolidation pair:

```
consolidation at last date: 153 chars before -> 86 chars after
```

153 is the hint the store assembles at that date, three lines. 86 is the same
question answered by the one summary line covering the members it summarizes. The
gap is 67 chars, and it is why a summary card exists: it is the line you pull, not
a cap on what gets injected.

## Cut

No decay engine, organizer, health check, unresolved queue, MCP server, cron,
embeddings model or config file. `retract` is one explicit write, not a decay
engine; `gaps` records one question, not a queue; the UI is a read-only page over
the same `recall`. The vector is a deterministic
**lexical-fuzzy vector** (96-dim hashed char n-grams) in `tools/hashvec.py` — not
semantic search, no key, no network after the one-time vocabulary download. The
gaps that remain are named in `docs/EVIDENCE.md` rather than left silent.

Two things are named there and are the next work, in order:

1. **An `Aspect` declaration**, so the store can say "I never recorded this"
   instead of injecting the nearest thing. `docs/CORPUS.md` measures seven
   abstention gates and all seven fail; the missing ingredient is a closed list
   of fields per entity type, not another threshold.
2. **A real embedder** (`bge-small-en-v1.5` or `all-MiniLM-L6-v2`, both free and
   local). It does not fix the five questions — semantic similarity ranks them
   *higher*, not lower — but it does fix the off-topic case and would let the
   0.20/0.80 split go back to 0.70/0.30, which is what the weight is worth on a
   leg that discriminates.
