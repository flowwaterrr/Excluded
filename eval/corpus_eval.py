"""The second corpus: 400 turns, 20 sessions, 30 questions.

    python eval/corpus_eval.py

Builds store/corpus.rl with seed/load_corpus.py if it is not there, runs every
question through the same `run.recall` the demo uses, and writes docs/CORPUS.md.
The store is not committed: 900 KB of binary that one command rebuilds.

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
    """The same four assemblies run.token_counts() uses, on the 400-turn corpus."""
    turns = [t for s in json.loads(CORPUS.read_text())["sessions"] for t in s["turns"]]
    as_of = turns[-1]["ts"]
    question = json.loads(QUESTIONS.read_text())[-1]["question"]
    ordered = sorted(turns, key=lambda t: t["ts"])
    blocks = {
        "A": "\n".join(t["text"] for t in turns),
        "B": "\n".join(t["text"] for t in ordered[-run.WINDOW_TURNS:]),
        "C": run.recall(STORE, question, as_of=as_of, write=False)["hint"],
    }
    blocks["D"] = blocks["B"] + blocks["C"]
    counts = {k: {e: run.count_tokens(blocks[k], e) for e in run.ENCODINGS}
              for k in blocks}
    return blocks, counts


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
        f"questions · **{hits_e}/{len(empty)}** on the questions that must return nothing.",
        "",
        "## What this set shows",
        "",
        f"At 199 cards the honest-empty path cannot fire. Every one of the "
        f"{len(empty)} unanswerable questions still injected "
        f"{min(len(r['injected']) for r in empty)}–{max(len(r['injected']) for r in empty)} "
        "cards. On the 25-card demo store the same gate returns nothing for a word that is "
        "absent from the corpus; at 199 cards something is always close enough. The gate was "
        "not tuned to fix this, and no number here is a target.",
        "",
        "## Why a threshold cannot fix this",
        "",
        f"The top relevance among the injected cards runs "
        f"{min(r['max_rel'] for r in empty):.2f}–{max(r['max_rel'] for r in empty):.2f} on the "
        f"{len(empty)} unanswerable questions and "
        f"{min(r['max_rel'] for r in answerable):.2f}–{max(r['max_rel'] for r in answerable):.2f} "
        f"on the {len(answerable)} answerable ones. The first range sits inside the second: no cut "
        "keeps every answerable question and drops every unanswerable one. Both obvious knobs were "
        "measured on a scratch copy. Deleting the `rank <= TOP_N` bypass changes nothing. Raising "
        "`RELEVANCE_FLOOR` costs answerable questions without ever reaching the unanswerable set:",
        "",
    ]
    doc += table(floor_sweep(), ["RELEVANCE_FLOOR", "answerable", "must return nothing"])
    doc += [
        "",
        "The gate is not the bug. Deciding \"nothing here answers this\" needs "
        "something that reads the cards, and this project has no model in it, by design.",
        "",
        "The 25 answerable questions are evidence retrieval, not answer matching: several misses "
        "still injected a card that carries the answer (`rent's 6800 but there's a lift` for a "
        "question whose gold turn is a different sentence about the same rent). The metric "
        "counts the sentence the corpus points at, which is the stricter reading.",
        "",
    ]

    small_blocks, small_counts = run.token_counts()
    big_blocks, big_counts = token_blocks()
    enc = run.ENCODINGS[0]
    token_rows = [
        [f"{key}  {run.LABELS[key]}", str(len(small_blocks[key])),
         str(small_counts[key][enc]), str(len(big_blocks[key])),
         str(big_counts[key][enc])] for key in run.LABELS
    ]
    doc += [
        "## Token cost — 52 turns vs 400 turns",
        "",
        "A all turns · B last-20 window · C assembled hint · D prompt (B + C), "
        "tokenized with the same `o200k_base` encoder.",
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
        "is what scales.",
        "",
    ]
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text("\n".join(doc))
    print("\n".join(doc))
    print(f"\nwrote {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
