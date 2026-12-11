# relate-memory

**A memory layer where every dropped memory has a written reason** — and the
reason lives in the same graph as the memory, so it can be grouped, audited, and
replayed at an earlier date.

| check | result |
|---|---|
| **reviewers' questions, seen** | **26/26** — 19/19 where the store holds the answer, 7/7 refusals where it does not. `eval/audit.json`, transcribed from their reports. Two of the 26 only pass because a field was declared after they named it |
| **reviewers' questions, not seen** | **13/26** on a later round written without showing me — single-hop 7/11, multi-hop 0/7, refusals 6/8. This is the number to judge the retriever by. **The 26 questions are not in this repo** — they were written outside it, so this is a self-report, not a run you can repeat; `eval/audit.json` holds the 26 that *are* here |
| tuning set (12 questions) | **11/12** |
| validation set (8, visible while the rules were built) | **8/8 validation (strict)** |
| sealed set (14, written once, hashed, never edited) | **14/14** |
| questions the store cannot answer | **6/6 refused on the 25-card store**, each one a `Gap` row — the 400-turn store declares no aspects and still refuses 0/5 (see the corpus row below) |
| prompt on 400 turns | **prompt is 256 of 4084 tokens (93.7%, mean over all 30 questions)**, of which 200 is the 20-turn window alone |

![the ledger page](docs/img/ledger.png)

That is the shipped page, asking *how old is pepper*. `c007` scores **1.15** —
higher than the card that answers, `c004` at 0.22 — and is dropped anyway, with
a name: it states `pet.health`, and the question asks `pet.age`. A text score
cannot tell those apart. A declaration can.

---

## What a similarity search cannot answer

A similarity search returns the top k and forgets the rest. Ask *why didn't that
memory surface* and there is nothing to read.

Here every candidate of every query gets one edge: `INJECTED`, or
`EXCLUDED {reason}`. `ledger` is then a `GROUP BY reason` over an authored
52-turn conversation:

```
$ python run.py ledger
date         candidates injected pulled full_chars  chars
2026-09-08            4        0      0        209      0
...
2026-10-29           24        2      0       1045    104

at                                 reason               n
2026-09-08T13:18:20+00:00          aspect_never_recorded 4
2026-09-27T11:32:31+00:00          aspect_mismatch      10
2026-09-27T11:32:31+00:00          below_similarity     1
last query q009 (...): shown 2 / pulled 0
```

`injected + excluded == candidates` is a test, not a promise. Fifteen fixed
reasons, one `if` each, listed in `demo/SCHEMA.md`.

Two of them are worth naming because they are why the prompt is small:

- **`aspect_mismatch`** — a memory about the same person, the wrong field.
- **`older_same_aspect`** — a later card already states that field, so this one
  loses even though its text still scores.

---

## Five things to try, each under a minute

```bash
python run.py why "how old is pepper"
```

```
  #  card   score    rel  aspect                verdict
  1  c007    1.15   0.95  pet.health            aspect_mismatch
  2  s03     1.10   0.93  -                     INJECTED
  3  c022    0.84   0.77  pet.health            aspect_mismatch
  4  c003    0.80   0.69  pet.name              aspect_mismatch
  ...
 12  c004    0.22   0.11  pet.age               INJECTED
```

One question, every candidate, sorted by text score — which is where the
interesting rows are: the top of the list is wrong, and the reason is a word.

```bash
cp store/memory.rl /tmp/try.rl
python run.py recall "what day is the halcyon interview" --store /tmp/try.rl
python run.py ledger
```

`recall` prints the candidates, the injected lines, and every exclusion with its
reason. Nothing is silent.

```bash
python run.py remember "pepper turned 10 this summer" --store /tmp/try.rl
python run.py recall "how old is pepper" --store /tmp/try.rl
```

The write path: one `Turn`, one `Card`, `FROM`, `MENTIONS`, the aspect, and a
`SUPERSEDED_BY {since}` on `c004`. Kill the process and the card is still there —
that is `eval.py` §4, both hashes printed.

A name the store has never seen becomes an `Entity` with `kind:'named'` — the
store does not know whether Marco is a person or a city, and saying `person`
would be a guess dressed as data. `--entity` still marks one as a person.

A card that declares a field is `pinned` by the lookup and comes back on the
next question, even in the same breath. A card with no declared field is
`in_window` instead: its turn is one of the twenty the prompt already carries,
so a second line saying the same thing would be the duplication this whole thing
exists to remove. That is the right default when the caller is assembling a
prompt and the wrong one when it is not — `recall` shows what memory knows, so
ask with `--no-window`:

```bash
python run.py remember "Marco lives in Lisbon and works as a chef" --store /tmp/try.rl
python run.py recall "where does Marco live" --store /tmp/try.rl --no-window
#   c002  north side, by the canal...     <- the user's own flat
#   c023  Marco lives in Lisbon...        <- the card just written
```

`c002` is a wrong neighbour: the declaration has no field for "someone else's
address", so the only card that states an address answers. The page passes
`hide_recent=False` for the same reason.

```bash
python run.py recall "how often do I feed Pepper" --store /tmp/try.rl
```

The store declares 24 fields (`tools/aspects.py`). `pet.feeding` is declared and
no card states it, so the answer is a `Gap`, not the nearest sentence.

```bash
python run.py probe P8
```

```
P8  what am i drinking now  (c005 -> c021 since 2026-10-25)
at 2026-10-24: i'm off coffee. milk tea now. oolong, light milk, no sugar
at 2026-10-30: back on jasmine. oolong was a phase
```

One store, one question, two clocks. The correction carries the instant it
happened (`SUPERSEDED_BY.since`), so replaying an earlier date does not rewrite
the past.

---

## How it uses Relate

- **Mode:** single file — `store/memory.rl`, 147 KB, committed. A judge can read
  the graph without running anything, and one file is the only bundle Relate
  v1.4.0 opens at a path named `memory.rl`.
- **Six labels, eight edges.**

```mermaid
graph LR
  T[Turn] -->|FROM| C[Card]
  C -->|MENTIONS| E[Entity]
  C -->|SUPERSEDED_BY since| C2[Card]
  C -->|SUMMARIZES| C3[Card]
  Q[Query] -->|INJECTED rank score| C
  Q -->|EXCLUDED reason| C
  Q -->|PULLED rank| C
  Q -->|UNANSWERED| G[Gap]
```

| label | props |
|---|---|
| `Turn` | `id, role, ts, text` — the raw conversation, 52 turns |
| `Card` | `id, text, first_sentence, status, ts, kind, access, aspect` — 22 facts + 3 summaries |
| `Entity` | `id, name, kind` — people, animals, places, orgs |
| `Query` | `id, ts, raw, keywords, budget_chars` |
| `Metric` | `id, ts, injected, excluded, chars, tokens` |
| `Gap` | `id, question, ts, reason` |

```
(:Card)-[:FROM]->(:Turn)                    (:Card)-[:MENTIONS]->(:Entity)
(:Card)-[:SUPERSEDED_BY {since}]->(:Card)   (:Card)-[:SUMMARIZES]->(:Card)
(:Query)-[:INJECTED {rank, score, source}]->(:Card)
(:Query)-[:EXCLUDED {reason}]->(:Card)      (:Query)-[:PULLED {rank}]->(:Card)
(:Query)-[:UNANSWERED]->(:Gap)
```

`INJECTED` means the card entered the prompt; `PULLED` means its detail was
actually opened, and only a pull moves `Card.access`. A card shown nine times
and never opened still reads `access: 0`.

`recall` uses Relate's native indexes — `SEARCH ... FULLTEXT SCORE` for BM25 and
`SEARCH ... VECTOR SCORE` for the hash vector, in one statement, fused in
Cypher. The aspect lookup, the gates and the budget live in Python, because a
card that fails a gate still needs its `EXCLUDED` edge.

## How the score is computed

```
rel   = 0.20 * sim + 0.80 * kw_norm            # gates only
score = 0.20 * sim + 0.80 * kw_norm
        + 0.15 * importance + 0.06 * recency + 0.05 * hop
```

`sim` is cosine over `tools/hashvec.py` — 96 dimensions of hashed character
trigrams, **lexical-fuzzy, not semantic**. On the 400-turn corpus it sits in
0.42–0.71 for every pair of English sentences and 1.00 only for a self-match, so
it carries a near-constant 0.29 into every `rel`; it gets 0.2 and the leg that
discriminates gets 0.8. That split is measured (`docs/EVIDENCE.md` §8), not
picked.

`hop` is the graph: 1.0 when the card mentions an entity the question names, 0.7
one hop, 0.4 two. As a weight it is a tiebreak and moves nothing. As a **gate**
it is load-bearing: a question that names an entity and no field is answered by
that entity's cards, whatever their text score — `tell me about pepper` admits
`c004` (the age) at `rel` 0.10, which neither similarity leg finds. When a field
*is* named, the field is the answer and a neighbour is noise, so the gate is off.

Two rings is a *computed* property, not a demonstrated one: the 0.4 score is
proved on a four-card graph built for the test, and on this store a multi-hop
question is answered by the one-ring gate or not at all — an outside reviewer
measured 0/7 on their own multi-hop questions. The denominator, so it is not a
matter of opinion: the shipped store has **6 entities and 25 cards**, one ring
fires on **7 of the 22** questions in `sealed.json` + `heldout.json`, and two
rings fire on **none of them** — no card is ever scored 0.4. A two-ring path
does exist in the data (`c003 —pepper→ c009 —northgate→ c010`, bridged also by
`c008`); what does not exist is a question whose answer sits at the far end of
one. The graph earns its keep on the ledger, the supersession chain and the
one-ring gate; not on two rings.

Gates, in order: `retracted`, `superseded` (as of the query clock), `locked`,
`self_echo`, `in_window`, `older_same_aspect`, `stale_citation`, the aspect
lookup, `aspect_mismatch`, then `rel < 0.35` / `median + 0.07`.

The two floors were calibrated for real embeddings; on this 96-dim vector the
0.35 barely bites and gate 2 does the work. Neither is tuned per question.

## What it measures

`python eval.py` regenerates every number below into `docs/EVIDENCE.md`;
`python eval/corpus_eval.py` regenerates `docs/CORPUS.md`;
`python eval/sealed_eval.py` regenerates `docs/SEALED.md`;
`python eval/audit_eval.py` regenerates `docs/AUDIT.md`.

`python eval/aspect_ablation.py` regenerates `docs/ABLATION.md`: the same
questions with the declaration removed, which is where 11/12 → 9/12 and 8/8 → 4/8
comes from. It needs the wheel and nothing else — it edits the copy with the
same package that reads it, so a CLI newer than the pinned package cannot break
it. `eval.py` is the only script that shells out to `relate`, and only to prove
that a second process sees the write.

`tests/test_review_regressions.py` is the other half of the audit: every
sentence an outside reviewer produced that used to do the wrong thing — a guess
landing on the wrong field, a name dropped for opening a sentence, a card
written and then hidden from its own author, a question with no content word
answered anyway — is a test. Nine of the eighteen are parametrised over two
tables, so a fix that helps one sentence and breaks its neighbour fails here
rather than in the next round of review.

| set | n | result | what it is |
|---|---:|---|---|
| audit | 26 | 26/26 · 19/19 answerable | `eval/audit.json`: the questions three outside reviewers asked on 2026-12-11, transcribed. The answer key is mine, the questions are not |
| tuning | 12 | 11/12 | built while the gates were tuned |
| validation | 8 | **8/8 validation (strict)** | `eval/heldout.json`; visible while the aspect table was written, so no longer a test set |
| sealed | 14 | 14/14 | `eval/sealed.json`, sha256 `1baab52a…`, never edited after the first score. 8 ask for a declared field, 4 ask for one nothing holds, 2 are paraphrases written to be awkward |
| second corpus | 30 | 18/30 · 0/5 | 400 turns, 199 cards, **no aspects declared** — open-world by design |
| blocked | 9 | 9/9 | cards that must not appear |

The 459 → 181 pair is the 52-turn demo: 26 of those 181 tokens are the memory
layer (14.4%), and the other 155 are the raw window the prompt also carries. At
400 turns:

| assembly | 52 turns | 400 turns |
|---|---:|---:|
| A all turns joined | 459 | 4084 |
| B last 20-turn window | 155 | 200 |
| C assembled hint | 26 | 56 |
| D prompt (B + C) | 181 | 256 |

The window stops growing while the history does not. The memory layer goes
4084 → 56 (98.6% smaller) and the prompt goes 4084 → 256 (93.7%). **The larger
number is the prompt; the memory layer is quoted on its own and never as the
prompt.**

Consolidation, at the last date: `consolidation at last date: 104 chars before -> 86 chars after`
— the four lines the store assembles for one question, against the single
summary line that covers them.

Seven probes ship: `P1` prints `the 14th` from the ranker and `the 21st` from the
`SUPERSEDED_BY` edge; `P2` prints `oolong` → `jasmine`; `P3` shows the locked
card blocked; `P4` shows `sparrow` injecting nothing; `P5` counts seven weeks
from an edge; `P6` compares a consolidated and unconsolidated hint; `P7` pulls a
card for real and reads the counter back; `P8` is the two-clock replay above.

## Setup and run

No Docker, no API key. One network call, once: `tiktoken` downloads its
vocabulary on first use. Pre-warm it offline with
`python -c "import tiktoken; tiktoken.get_encoding('o200k_base')"` — after that
nothing in this repo touches the network. Python 3.9+.

```bash
curl -sSfL https://relatedb.ai/install.sh | bash   # the CLI
relate telemetry off                               # it reports usage by default
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
cp store/memory.rl /tmp/try.rl
python run.py recall "what day is the halcyon interview" --store /tmp/try.rl
python run.py ledger
python eval.py                                     # rewrites docs/EVIDENCE.md
pytest -q                                          # 67 tests
```

`python serve.py` serves the page at `http://127.0.0.1:8000/`. It writes to
`store/demo.rl`, a git-ignored copy, so the committed store stays clean and a
restart still proves the write survived. A question typed into the page is
recorded like any other: ask three questions, then run
`python run.py ledger --store store/demo.rl` and the `EXCLUDED` edges from
those three clicks are in the counts.

Five commands write to a store: `recall` (it records the `INJECTED` /
`EXCLUDED` edges), `remember`, `supersede`, `retract` and `probe P7` — plus
`/api/ask`, which is `recall` with the write left on. Run them on a copy, never
on the committed one.

The CLI and the wheel install separately: `import relate` fails with the binary
alone. `pyproject.toml` pins the wheel to 1.4.0; `install.sh` takes the newest
CLI. A newer CLI is fine — it reads the store this repo ships. A newer
**package** is not: it writes a snapshot the older CLI cannot open. `eval.py`
says that in one sentence instead of failing with a `KeyError`, and says
`relate` is missing from `PATH` in another.

## Honest limits

- **The corpora are written, not captured.** 52 turns and 400 turns, both
  authored to exercise the gates. Every number here is a number about this data.
- **`heldout.json` is a validation set now.** Its eight questions were visible
  when the aspect table was authored. The sealed file exists because that claim
  stopped being true.
- **The sealed set is n=14, one author, one corpus.** It tests that the
  declaration survives a new phrasing, not that the store discovers a new field.
- **An outside reviewer's third round scored 13/26** — 26 questions I have never
  seen, single-hop 7/11, multi-hop 0/7, refusals 6/8. The audit set above is the
  round where the questions were still in front of me; this is the number that
  does not have that excuse, and it is lower. Every miss in it is a paraphrase
  into a field the store declares but phrases differently, or a multi-hop
  question the one-ring gate cannot reach. **Those 26 questions are not in this
  repo and there is no script that re-scores them** — they were handed over
  outside it. So this line is a self-report, quoted as a self-report, and it is
  the one number on this page a reader cannot recompute. `eval/audit.json` is
  the set that is here; this is the set that is not.
- **Scale is 25 cards.** The second corpus has 199 and no aspects. Nothing here
  says what happens at 25,000.
- **The vector is lexical-fuzzy.** `how old is pepper` works because the field is
  declared, not because the vector understood it. A paraphrase into a field the
  store never declared still fails.
- **The blocked table reads 9/9 because the gates are not tuned to keep it
  there.** `c015` used to leak on *anything I should know about this week*; it is
  refused now because that question has no content word to look up, not because
  a rule names it.
- **A failed experiment is recorded**: routing the stop-word-stripped
  `keywords()` into the BM25 query dropped an independent 16-question probe from
  7/16 to 4/16. The query is untouched, and `EVIDENCE.md` says why.

## Cut

No decay engine, organizer, health check, unresolved queue, MCP server, cron,
embedding model in-process or config file. `retract` is one explicit write, not
a decay engine; `gaps` records questions, not a queue; the UI is one page over
the same `recall`. The next two things, in order, are named in
`docs/EVIDENCE.md` §7: more declared aspects, and a real embedder
(`bge-small-en-v1.5` or `all-MiniLM-L6-v2`, both free and local) — which fixes
off-topic phrasing but does **not** make an undeclared field answerable.
