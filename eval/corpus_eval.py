"""The second corpus: 400 turns, 20 sessions, 30 questions.

    python eval/corpus_eval.py

Builds store/corpus.rl with seed/load_corpus.py if it is not there, runs every
question through the same `run.recall` the demo uses, and writes docs/CORPUS.md.
The store is committed: 900 KB of binary that one command rebuilds.

Ground truth is the corpus's own: a question is answered when an injected card
came FROM one of its `supporting_turn_ids`. Questions with no supporting turns
expect nothing injected at all.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import run  # noqa: E402

CORPUS = ROOT / "eval" / "corpus.json"
QUESTIONS = ROOT / "eval" / "questions.json"
STORE = ROOT / "store" / "corpus.rl"
DOC = ROOT / "docs" / "CORPUS.md"


def ensure_store() -> None:
    if not STORE.exists():
        subprocess.run([sys.executable, str(ROOT / "seed" / "load_corpus.py")], check=True)


def score() -> list[dict]:
    questions = json.loads(QUESTIONS.read_text())
    turns = [t for s in json.loads(CORPUS.read_text())["sessions"] for t in s["turns"]]
    as_of = turns[-1]["ts"]
    db = run.open_store(STORE, read_only=True)
    out = []
    try:
        for case in questions:
            result = run.recall(STORE, case["question"], as_of=as_of, write=False)
            injected = [c["id"] for c in result["injected"]]
            rows = [dict(r) for r in db.execute(
                "MATCH (c:Card) WHERE c.id IN $ids RETURN c.turn AS turn", {"ids": injected})]
            got = {r["turn"] for r in rows}
            gold = set(case["supporting_turn_ids"])
            hit = (not injected) if not gold else bool(got & gold)
            out.append({"question": case["question"], "gold": gold, "injected": injected,
                        "got": got & gold, "hit": hit,
                        "max_rel": max((c["rel"] for c in result["injected"]),
                                       default=0.0)})
    finally:
        db.close()
    return out


OFFTOPIC = [
    "what's her passport number?",
    "which airline did she fly with?",
    "what's the wifi password?",
    "how much did the laptop cost?",
    "what colour is her car?",
    "who is her landlord?",
    "what's her bank account number?",
    "which gym does she go to?",
]


def offtopic_block() -> list[list[str]]:
    """The easy kind of unanswerable: the store has never seen these words.

    The five in `eval/questions.json` are the hard kind — the entity is there
    and only the attribute is missing. If the store cannot refuse these, it
    cannot refuse anything, and the five are a boundary rather than a bug.
    """
    turns = [t for s in json.loads(CORPUS.read_text())["sessions"] for t in s["turns"]]
    as_of = turns[-1]["ts"]
    rows = []
    for question in OFFTOPIC:
        result = run.recall(STORE, question, as_of=as_of, write=False)
        top = max((c["rel"] for c in result["injected"]), default=0.0)
        rows.append([question, str(len(result["injected"])), f"{top:.2f}"])
    return rows


def table(rows: list[list[str]], header: list[str]) -> list[str]:
    widths = [max(len(header[i]), *(len(r[i]) for r in rows)) for i in range(len(header))]
    line = lambda cells: "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cells)) + " |"
    return [line(header), "|" + "|".join("-" * (w + 2) for w in widths) + "|"] + \
           [line(r) for r in rows]


def floor_sweep() -> list[list[str]]:
    """RELEVANCE_FLOOR raised in-process: what each setting buys and costs."""
    questions = json.loads(QUESTIONS.read_text())
    turns = [t for s in json.loads(CORPUS.read_text())["sessions"] for t in s["turns"]]
    as_of = turns[-1]["ts"]
    original = run.RELEVANCE_FLOOR
    db = run.open_store(STORE, read_only=True)
    out = []
    try:
        for floor in (0.35, 0.55, 0.65, 0.75):
            run.RELEVANCE_FLOOR = floor
            hits = kept_empty = 0
            for case in questions:
                result = run.recall(STORE, case["question"], as_of=as_of, write=False)
                injected = [c["id"] for c in result["injected"]]
                gold = set(case["supporting_turn_ids"])
                if not gold:
                    kept_empty += not injected
                    continue
                got = {dict(r)["turn"] for r in db.execute(
                    "MATCH (c:Card) WHERE c.id IN $ids RETURN c.turn AS turn",
                    {"ids": injected})}
                hits += bool(got & gold)
            out.append([f"{floor:.2f}", f"{hits}/{sum(1 for q in questions if q['supporting_turn_ids'])}",
                        f"{kept_empty}/{sum(1 for q in questions if not q['supporting_turn_ids'])}"])
    finally:
        run.RELEVANCE_FLOOR = original
        db.close()
    return out


def token_blocks() -> tuple[dict, dict]:
    """The same four assemblies run.token_counts() uses, on the 400-turn corpus.

    C is the mean over the corpus's own thirty questions, not one of them. A
    single question is a single question: it was `questions.json[-1]`, and a
    reader had no way to tell whether the saving it produced was typical. A
    question that is refused contributes an empty hint, which is the cheapest
    possible C and the least useful possible answer, so the mean is reported
    next to the hit rate and not instead of it.
    """
    turns = [t for s in json.loads(CORPUS.read_text())["sessions"] for t in s["turns"]]
    as_of = turns[-1]["ts"]
    questions = json.loads(QUESTIONS.read_text())
    ordered = sorted(turns, key=lambda t: t["ts"])
    a_text = "\n".join(t["text"] for t in turns)
    b_text = "\n".join(t["text"] for t in ordered[-run.WINDOW_TURNS:])
    hints = [run.recall(STORE, case["question"], as_of=as_of, write=False)["hint"]
             for case in questions]
    n = len(hints)
    c_chars = round(sum(len(h) for h in hints) / n)
    chars = {"A": len(a_text), "B": len(b_text), "C": c_chars, "D": len(b_text) + c_chars}
    counts = {"A": {e: run.count_tokens(a_text, e) for e in run.ENCODINGS},
              "B": {e: run.count_tokens(b_text, e) for e in run.ENCODINGS},
              "C": {e: round(sum(run.count_tokens(h, e) for h in hints) / n)
                    for e in run.ENCODINGS}}
    counts["D"] = {e: counts["B"][e] + counts["C"][e] for e in run.ENCODINGS}
    return chars, counts


def main() -> None:
    ensure_store()
    results = score()
    rows = [[str(n), r["question"], ", ".join(sorted(r["gold"])) or "nothing",
             ", ".join(r["injected"]) or "-",
             ("hit " + ", ".join(sorted(r["got"]))) if r["got"] else
             ("hit: nothing injected" if r["hit"] else "MISS")]
            for n, r in enumerate(results, start=1)]
    answerable = [r for r in results if r["gold"]]
    empty = [r for r in results if not r["gold"]]
    hits = sum(r["hit"] for r in results)
    hits_a = sum(r["hit"] for r in answerable)
    hits_e = sum(r["hit"] for r in empty)

    doc = [
        "# second corpus (30) — 400 turns, 30 questions",
        "> Tuned set: the 0.20/0.80 split was chosen on this data, so the accuracy "
        "numbers below are tuning numbers, not held-out ones.",
        "",
        "Generated by `python eval/corpus_eval.py`. The store is `store/corpus.rl`, committed,",
        "built by `python seed/load_corpus.py` from `eval/corpus.json`. `eval/questions.json`",
        "is the corpus's own question set, copied verbatim.",
        "",
        "Card rule (a rule, not a list, because 400 turns cannot be curated by hand): an ivy",
        "turn becomes a Card when it is at least 30 characters long. sol's turns are prompts;",
        "a bare acknowledgement is shorter than that. 199 of 200 ivy turns qualify.",
        "",
        "A question is answered when an injected card came `FROM` one of its",
        "`supporting_turn_ids`. Questions with no supporting turns expect nothing injected.",
        "",
        "**This store has one edge type and only one: 199 `FROM` edges.** No `Entity`, no",
        "summary card, no `SUPERSEDED_BY` — the corpus ships no annotation for any of them and",
        "inventing one would be fabricated data. So this set measures the two SEARCH legs, not",
        "the graph: `hop` is 0 for every card here, and nothing on this page is evidence that",
        "the graph helps. That is what `store/memory.rl` and `docs/EVIDENCE.md` are for.",
        "",
    ]
    doc += table(rows, ["#", "question", "gold turn", "injected", "evidence"])
    doc += [
        "",
        f"**{hits}/{len(results)}** evidence · **{hits_a}/{len(answerable)}** on the answerable "
        f"questions · **{hits_e}/{len(empty)}** on the {len(empty)} questions whose answer the "
        "corpus never states.",
        "",
        "## The zero is the finding",
        "",
        "The five are not a number left to fix. Each names an entity this store knows and asks "
        "for an attribute it never records: the dog's breed, the new flat's floor, the "
        "hospital's full name, the coffee shop's name, where her family lives. For every one "
        "of them the store injects cards that are genuinely about the right entity — "
        "`moved. new place has a lift. no more six floors` is about the new flat. It just "
        "never says which floor. Telling \"this is about it\" apart from \"this states it\" is "
        "the whole problem, and similarity cannot do it.",
        "",
        "That is not only true of the hard five. These eight ask about things the corpus never "
        "mentions at all — the easy kind. Two are now refused outright, because no content "
        "word of the question appears anywhere in the store. The other six share a word with "
        "the corpus (`car`, `laptop`, `gym`) and are still answered with five to seven cards: "
        "shared vocabulary is not shared meaning, and this store declares no fields to fall "
        "back on:",
        "",
    ]
    doc += table(offtopic_block(), ["question about something absent", "injected", "top rel"])
    doc += [
        "",
        "## Seven gates, measured",
        "",
        "Every one of these was tried against this store. The off-topic table above and the "
        "`RELEVANCE_FLOOR` sweep below are regenerated by this command; the other five rows were "
        "measured by hand and are recorded here so the next person does not spend the same "
        "evening on them.",
        "",
        "| gate | what it does on 199 cards |",
        "|---|---|",
        "| content-word coverage of the question against the whole corpus, cut at 0.34 | "
        "fires on **0 of 30**: unanswerable coverage is 0.50–1.00, answerable 0.50–1.00 |",
        "| `RELEVANCE_FLOOR` raised 0.35 → 0.75 | answerable falls 18/25 → 12/25, "
        "**0/5 refused at every setting** |",
        "| the question's rarest term must appear in the injected cards | **3/5** refused, and "
        "**11/25** answerable refused with them |",
        "| candidate pool widened 40 → 200 | no change: 18/25, 0/5 |",
        "| IDF-weighted query coverage, cut at 0.40 | **4/5** and **8/8** off-topic refused — but "
        "15/25 answerable, and `probe P1` returns nothing because `c016` never says `halcyon` |",
        "| top score minus the round's median | off-topic 0.34–0.65, answerable 0.37–0.81: one "
        "range inside the other |",
        "| IDF-weighted word vectors, 2048 dims, unrelated pairs at 0.00 | off-topic drops to "
        "0.19–0.29 and `sparrow` to 0.00, but the five still read **0.17–0.31** against an "
        "answerable floor of **0.19** |",
        "",
        "What was measured here is an IDF word vector (2048 dims). MiniLM and "
        "bge-small were not run — the sentence below is an argument from that "
        "measurement, not a second measurement.",
        "The last row is the one that matters. A real embedding — the 384-dim MiniLM or "
        "bge-small the leaderboard entries use — would move that floor, not remove the overlap, "
        "and it moves it the wrong way here: `which floor is the new flat on` and "
        "`moved. new place has a lift` are *semantically close*. A model asked for the floor "
        "scores the card that mentions floors higher, not lower. Swapping the embedder is worth "
        "doing for the off-topic case and for the weight split; it does not fix these five.",
        "",
        f"The top relevance among the injected cards runs "
        f"{min(r['max_rel'] for r in empty):.2f}–{max(r['max_rel'] for r in empty):.2f} on the "
        f"{len(empty)} unanswerable questions and "
        f"{min(r['max_rel'] for r in answerable):.2f}–{max(r['max_rel'] for r in answerable):.2f} "
        f"on the {len(answerable)} answerable ones. The first range sits inside the second, so no "
        "cut keeps every answerable question and drops every unanswerable one:",
        "",
    ]
    doc += table(floor_sweep(), ["RELEVANCE_FLOOR", "answerable", "no answer stated"])
    doc += [
        "",
        "The gate is not the bug. What the five need is a **closed world**: a declaration of "
        "which fields this record is supposed to cover, so that \"absent\" can mean \"never "
        "stated\" instead of \"not in this sentence\". This store is open-world — 199 free-text "
        "cards — so absent means nothing, and no threshold changes that. The next step is an "
        "`Aspect` table (pet: name, breed, weight, feeding, vet; place: floor, rent, lift; "
        "shop: name, wage, hours) with a `Gap` written when a covered field has no card. That is "
        "a declaration, like the alias table in `memory-palace-gateway`, not an inference.",
        "",
        "The 25 answerable questions are evidence retrieval, not answer matching: several misses "
        "still injected a card that carries the answer (`rent's 6800 but there's a lift` for a "
        "question whose gold turn is a different sentence about the same rent). The metric "
        "counts the sentence the corpus points at, which is the stricter reading.",
        "",
    ]

    small_blocks, small_counts = run.token_counts()
    big_chars, big_counts = token_blocks()
    enc = run.ENCODINGS[0]
    token_rows = [
        [f"{key}  {run.LABELS[key]}", str(len(small_blocks[key])),
         str(small_counts[key][enc]), str(big_chars[key]),
         str(big_counts[key][enc])] for key in run.LABELS
    ]
    doc += [
        "## Token cost — 52 turns vs 400 turns",
        "",
        "A all turns · B last-20 window · C assembled hint · D prompt (B + C), "
        "tokenized with the same `o200k_base` encoder. The 400-turn column for C and D "
        "is the **mean over all 30 questions**, not one question.",
        "",
    ]
    doc += table(token_rows, ["assembly", "52 chars", "52 tokens",
                              "400 chars", "400 tokens"])
    doc += [
        "",
        f"prompt (D) vs all turns (A): "
        f"{1 - small_counts['D'][enc] / small_counts['A'][enc]:.1%} saved at 52 turns, "
        f"{1 - big_counts['D'][enc] / big_counts['A'][enc]:.1%} at 400 turns. "
        "The window cost stays fixed while the history grows; the memory layer "
        "is what scales. Read that saving next to the accuracy above: "
        f"{hits_a}/{len(answerable)} answerable and {hits_e}/{len(empty)} refused. "
        "A refused question is the cheapest hint there is, so a saving that grows "
        "while the hit rate falls is not a saving.",
        "",
    ]
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text("\n".join(doc))
    print("\n".join(doc))
    print(f"\nwrote {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
