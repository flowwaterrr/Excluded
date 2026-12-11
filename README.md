# relate-memory

**Every memory that does not make it into the prompt leaves a reason behind** —
and the reason is an edge in the same graph as the memory, so a dropped memory
can be counted, audited, and replayed at an earlier date.

## Try it in two minutes

```bash
curl -sSfL https://relatedb.ai/install.sh | bash   # the Relate CLI
relate telemetry off                               # it reports usage by default
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
cp store/memory.rl /tmp/try.rl                     # every write goes to the copy
python run.py why "how old is pepper"
```

Python 3.9+, no Docker, no API key. One network call, once: `tiktoken` downloads
its vocabulary on first use.

Three commands, if you would rather measure than read:

```bash
python run.py probe P1        # the same question, with and without the edge
python eval/baseline.py       # this retrieval against two naive ones, 60 questions
python -m pytest -q           # the whole suite, offline
```

`probe P1` prints `baseline: the 14th` and `graph: the 21st`. `baseline.py`
prints `docs/BASELINE.md`: injecting every candidate scores 10/12 and 3/8 where
this one scores 11/12 and 8/8, and spends 64047 characters to 4049 doing it.

## One question, every candidate

```
Q  how old is pepper
  #  card   score    rel  aspect                verdict
  1  c007    1.15   0.95  pet.health            aspect_mismatch
  2  s03     1.10   0.93  -                     INJECTED
  3  c022    0.84   0.77  pet.health            aspect_mismatch
  4  c003    0.80   0.69  pet.name              aspect_mismatch
  ...
 12  c004    0.22   0.11  pet.age               INJECTED
```

The card at the top scores **1.15**. The one that answers scores **0.22**. Both
are sentences about the same dog, so no text score can separate them — the
separation is one word of metadata: `c007` states `pet.health`, the question asks
`pet.age`. A declaration can tell them apart. A cosine cannot.

Three ideas, and the rest of this page is detail:

- **`EXCLUDED {reason}`** — every candidate that did not make it carries an edge
  with a fixed reason. Fifteen reasons, one `if` each. Nothing is dropped
  silently, so `injected + excluded == candidates` is a test rather than a
  promise.
- **`aspect`** — every card declares which field of the user's life it states:
  `pet.age`, `home.rent`, `job.interview.date` (24 declared in
  `tools/aspects.py`). A question that names a field is answered by the card that
  declares it, whatever the text score says.
- **`Gap`** — the field is declared and no card holds it, so the answer is "never
  recorded" instead of the nearest sentence.

![the ledger page](docs/img/ledger.png)

## What it is

`ledger` is a `GROUP BY reason` over an authored 52-turn conversation — the table
a similarity search cannot produce, because it never records what it dropped:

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

Two of the fifteen are worth naming, because they are why the prompt is small:

- **`aspect_mismatch`** — a memory about the same person, the wrong field.
- **`older_same_aspect`** — a later card already states that field, so this one
  loses even though its text still scores.

The write path is one command, and it writes a memory rather than a string:

```bash
python run.py remember "pepper turned 10 this summer" --store /tmp/try.rl
python run.py recall "how old is pepper" --no-window --store /tmp/try.rl
```

One `Turn`, one `Card`, `FROM`, `MENTIONS`, the aspect, and a
`SUPERSEDED_BY {since}` on `c004`. Kill the process and the card is still there —
`eval.py` §4 prints both hashes. A name the store has never seen becomes an
`Entity` with `kind:'named'`: the store does not know whether Marco is a person
or a city, and saying `person` would be a guess dressed as data.

`--no-window` is in that command because the turn just written is inside the
20-turn window, and a card read out of the window is excluded as `in_window`
instead of being injected twice. `c023` returns above either way: it declares
`pet.age`, and the aspect lookup runs before the window gate. A card that
declares no aspect needs the flag — `remember "my favourite fruit is mango"`
then the same question reads `in_window` without it and injects `c023` with it.
The page passes `hide_recent=False` for the same reason.

The correction carries the instant it happened, so replaying an earlier date does
not rewrite the past:

```
$ python run.py probe P8
P8  what am i drinking now  (c005 -> c021 since 2026-10-25)
at 2026-10-24: i'm off coffee. milk tea now. oolong, light milk, no sugar
at 2026-10-30: back on jasmine. oolong was a phase
```

### How it uses Relate

- **Mode:** single file — `store/memory.rl`, 147 KB, committed. A judge can read
  the graph without running anything, and one file is the only bundle the
  package opens at a path named `memory.rl`.
- **Six labels, eight edges** — seven of them on disk; the eighth, `PULLED`,
  appears the first time a card is opened and is why `INJECTED` is not a read.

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
actually opened, and only a pull moves `Card.access`. A card shown nine times and
never opened still reads `access: 0`.

`recall` uses Relate's native indexes — `SEARCH ... FULLTEXT SCORE` for BM25 and
`SEARCH ... VECTOR SCORE` for the hash vector, in one statement, fused in Cypher.
The aspect lookup, the gates and the budget live in Python, because a card that
fails a gate still needs its `EXCLUDED` edge.

## Results — every row carries the same baseline

`python eval/aspect_ablation.py` removes one property from a copy of the store —
`MATCH (c:Card) REMOVE c.aspect` — and re-asks every question. Same store, same
questions, same weights, same thresholds. The only thing that changes is whether
a card declares a field, so the right-hand column is what this project would
score if its one idea were deleted:

| set | n | result | declaration removed | what it is |
|---|---:|---:|---:|---|
| tuning | 12 | **11/12** | 9/12 | built while the gates were tuned |
| validation | 8 | **8/8** | 4/8 | `eval/heldout.json`; visible while the aspect table was written, so no longer a test set |
| sealed | 14 | **14/14** | 9/14 | `eval/sealed.json`, sha256 `1baab52a…`, never edited after the first score. 8 ask for a declared field, 4 ask for one nothing holds, 2 are paraphrases written to be awkward |
| audit | 26 | **26/26** · 19/19 answerable | 15/26 | `eval/audit.json`: the questions three outside reviewers asked. The answer key is mine, the questions are not. Two of the 26 only pass because a field was declared after they named it |
| blocked | 9 | **9/9** | 7/9 | cards that must not appear, scored separately — a hit count says nothing about them |
| abstention | 6 | **6/6 refused** | 4/6 | declared field, no card, so a `Gap` |
| second corpus | 30 | 18/30 · **0/5 refused** | no declaration at all | 400 turns, 199 cards — this *is* the ablation, at 199 cards |

Every row moves when the declaration is removed. That is the claim, and the
right-hand column is the evidence for it: a gate tuned to this data would not
collapse in the same place when a single property is deleted from the nodes.

### Two naive policies, the same questions

`python eval/baseline.py` regenerates `docs/BASELINE.md`: the same sixty
questions answered three ways — every candidate injected, the top three by text
score with no gate at all, and the shipped pipeline:

| policy | tuning 12 | validation 8 | sealed 14 | audit 26 | chars injected |
|---|---:|---:|---:|---:|---:|
| inject every candidate | 10/12 | 3/8 | 9/14 | 19/26 | 64047 |
| top 3 by text score, no gates | 7/12 | 4/8 | 3/14 | 9/26 | 8085 |
| shipped | **11/12** | **8/8** | **14/14** | **26/26** | **4049** |

A policy that injects everything cannot refuse anything, so it loses every
question that expects an empty prompt — and it spends sixteen times the
characters to do it. The shipped column is the cheapest of the three and the best
on every set: the gates pay for themselves in both directions.

The second corpus is the same experiment at 199 cards instead of 25, and it
refuses **none** of its five unanswerable questions — because it declares no
aspects, so `aspect_never_recorded` has nothing to fire on. The failure and the
fix are the same fact; the mechanism is spelled out under [Honest
limits](#honest-limits--five).

`python eval.py` regenerates the first six rows into `docs/EVIDENCE.md`;
`python eval/corpus_eval.py` regenerates the second-corpus row into
`docs/CORPUS.md`; `python eval/sealed_eval.py` and `python eval/audit_eval.py`
regenerate `docs/SEALED.md` and `docs/AUDIT.md`; the ablation table itself is
`docs/ABLATION.md`. `eval.py` is the only script that shells out to `relate`, and
only to prove that a second process sees the write.

### The token cost, which is the point of a memory layer

The 459 → 181 pair is the 52-turn demo: 26 of those 181 tokens are the memory
layer (14.4%), and the other 155 are the raw window the prompt also carries. At
400 turns, the prompt is 256 of 4084 tokens (93.7%, mean over all 30 questions),
of which 200 is the 20-turn window alone:

| assembly | 52 turns | 400 turns |
|---|---:|---:|
| A all turns joined | 459 | 4084 |
| B last 20-turn window | 155 | 200 |
| C assembled hint | 26 | 56 |
| D prompt (B + C) | 181 | 256 |

The window stops growing while the history does not. The memory layer goes
4084 → 56 (98.6% smaller) and the prompt goes 4084 → 256 (93.7%). **The larger
number is the prompt; the memory layer is quoted on its own and never as the
prompt.** Consolidation, at the last date: `consolidation at last date: 104 chars before -> 86 chars after`
— the four lines the store assembles for one question, against the single
summary line that covers them.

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

Two rings is a *computed* property, not a demonstrated one. The denominator, so
it is not a matter of opinion: the shipped store has **6 entities and 25 cards**,
one ring fires on **7 of the 22** questions in `sealed.json` + `heldout.json`, and
two rings fire on **none of them** — no card is ever scored 0.4. A two-ring path
does exist in the data (`c003 —pepper→ c009 —northgate→ c010`, bridged also by
`c008`); what does not exist is a question whose answer sits at the far end of
one. The graph earns its keep on the ledger, the supersession chain and the
one-ring gate; not on two rings.

That last clause is measured rather than argued: `python eval/edge_ablation.py`
deletes one relation at a time on a copy of the store. Drop `MENTIONS` and one
audit question breaks (26/26 → 25/26) — that is the one-ring gate, priced. Drop
`SUPERSEDED_BY` and nothing moves on any of the sixty, which is the honest way
to say that the successor chain's job is the replay, not the ranker
(`docs/EDGES.md`).

Gates, in order: `retracted`, `superseded` (as of the query clock), `locked`,
`self_echo`, `in_window`, `older_same_aspect`, `stale_citation`, the aspect
lookup, `aspect_mismatch`, then `rel < 0.35` / `median + 0.07`. The two floors
were calibrated for real embeddings; on this 96-dim vector the 0.35 barely bites
and gate 2 does the work. Neither is tuned per question.

## Honest limits — five

Each line is the fact, what follows from it, and where to check.

1. **The corpora are written, not captured.** 52 turns and 400 turns, both
   authored to exercise the gates, so every number here is a number about this
   data — not about anyone's real chat history. → `docs/CORPUS.md`
2. **On a reviewer's unseen questions it scores 13/26** (single-hop 7/11,
   multi-hop 0/7, refusals 6/8), so one blind question in two lands.
   **Those 26 questions are not in this repo and no script re-scores them** —
   they were handed over outside it, which makes this the one number on this page
   a reader cannot recompute. It is quoted as a self-report, and it is the number
   to judge the retriever by. → `eval/audit.json` is the set that *is* here
3. **The 400-turn store refuses 0 of its 5 unanswerable questions** because it
   declares no aspects — `aspect_never_recorded` has nothing to fire on. That is
   not a threshold miss; it is the ablation at 199 cards, and it is why the
   refusal mechanism is a property of the declaration rather than of the ranking.
   → `docs/ABLATION.md`, `docs/CORPUS.md`
4. **The sealed set is n=14, one author, one corpus**, so it shows that the
   declaration survives a new phrasing — not that the store discovers a new
   field. n=14 at 14/14 has a 95% interval of 78.5%–100%. → `docs/SEALED.md`
5. **The vector is lexical-fuzzy and the store is 25 cards.** `how old is pepper`
   works because the field is declared, not because the vector understood it, and
   nothing here says what happens at 25,000 cards. → `docs/EVIDENCE.md` §7

One failed experiment is recorded rather than hidden: routing the
stop-word-stripped `keywords()` into the BM25 query dropped an independent
16-question probe from 7/16 to 4/16. The query is untouched, and `EVIDENCE.md`
says why.

## How it was built — and what runs at runtime

Two different questions, and the answer is not the same for both.

**In development:** the code was written with **DeepSeek V4.1 Flash**, and reviewed
by **Claude** — the reviewer's findings are the regression file in
`tests/test_review_regressions.py`, one test per counter-example. The demo video's
narration uses **Muse**'s built-in voice.

**At runtime: no model, no API key, no network.** `recall`, `remember`, `ledger`,
`eval.py` and the page are Python over the Relate package. There is no LLM call to
make, because a memory layer does not need one: the ranking is BM25 fused with a
hash vector, and the thing that decides an answer is a declaration in the graph,
not a model. The single network call in this repo is `tiktoken` fetching its
vocabulary on first use — pre-warm it and even that is gone.

## Cut

No decay engine, organizer, health check, unresolved queue, MCP server, cron,
embedding model in-process or config file. `retract` is one explicit write, not
a decay engine; `gaps` records questions, not a queue; the UI is one page over
the same `recall`. The next two things, in order, are named in
`docs/EVIDENCE.md` §7: more declared aspects, and a real embedder
(`bge-small-en-v1.5` or `all-MiniLM-L6-v2`, both free and local) — which fixes
off-topic phrasing but does **not** make an undeclared field answerable.

Seven probes ship: `P1` prints `the 14th` from the ranker and `the 21st` from the
`SUPERSEDED_BY` edge; `P2` prints `oolong` → `jasmine`; `P3` shows the locked
card blocked; `P4` shows `sparrow` injecting nothing; `P5` counts seven weeks
from an edge; `P6` compares a consolidated and unconsolidated hint; `P7` pulls a
card for real and reads the counter back; `P8` is the two-clock replay above.

## Setup notes

`python serve.py` serves the page at `http://127.0.0.1:8000/`. It writes to
`store/demo.rl`, a git-ignored copy, so the committed store stays clean and a
restart still proves the write survived. A question typed into the page is
recorded like any other: ask three questions, then run
`python run.py ledger --store store/demo.rl` and the `EXCLUDED` edges from those
three clicks are in the counts.

Opening a card on the page reveals its text and writes nothing: the page is the
read view. A `PULLED` edge comes from `recall --pull` and from `probe P7`, and
only those move `Card.access`.

Five commands write to a store: `recall` (it records the `INJECTED` / `EXCLUDED`
edges), `remember`, `supersede`, `retract` and `probe P7` — plus `/api/ask`,
which is `recall` with the write left on. Run them on a copy, never on the
committed one.

The CLI and the wheel install separately: `import relate` fails with the binary
alone. `pyproject.toml` pins the wheel to 1.6.0, the release `install.sh` hands
out today; the two were verified together and separately.

Every number in this repo was recomputed on **both** 1.4.0 and 1.6.0, with each
version's own CLI: `CORPUS.md`, `SEALED.md`, `AUDIT.md` and `ABLATION.md` came out
byte-identical and `store/memory.rl` stayed at `1d53e8f1…`. The only line that
moves is the header of `EVIDENCE.md`, because it names the version. So the pin is
a convenience, not a compatibility cliff. The one real cliff is mixing them: a
newer **package** writes a snapshot an older **CLI** cannot open, so `eval.py`
says that in one sentence instead of failing with a `KeyError`, and says `relate`
is missing from `PATH` in another.
