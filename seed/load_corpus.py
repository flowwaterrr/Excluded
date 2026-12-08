"""eval/corpus.json -> store/corpus.rl.

The demo store (52 turns, 22 cards) is hand-curated. This one is the second
corpus: 400 turns, 20 sessions, 200 of them ivy's. The card rule has to be a
rule here, not a list:

    an ivy turn becomes a Card when it is long enough to assert something
    (>= 30 chars); sol's turns are prompts, and a bare acknowledgement is
    shorter than that. 199 of the 200 ivy turns qualify.

Nothing in run.py changes, because `run.recall(path, question)` reads whatever
labels it finds. What this store actually holds is smaller than the demo one:
`Card`, `Turn` and `FROM`, and nothing else. No `Entity` nodes, so `hop` is
empty here; no `SUPERSEDED_BY`, so no edge can correct a ranking. The 16/30 in
`docs/CORPUS.md` is therefore a number about the embedder and the gates, not
about the relations, and the token table beside it inherits the same caveat.

No entities, no summaries, no supersedes: the corpus ships no annotation for
any of them, and inventing a gazetteer would be fabricated data. So this store
has one edge type, 199 FROM edges, and it measures the two SEARCH legs, not the
graph.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import relate  # noqa: E402
from tools.hashvec import hashvec  # noqa: E402

CORPUS = ROOT / "eval" / "corpus.json"
STORE = ROOT / "store" / "corpus.rl"
MIN_CHARS = 30

def utc_ts(value: str) -> str:
    return datetime.fromisoformat(value).astimezone(timezone.utc).isoformat()


def first_sentence(text: str) -> str:
    for mark in ".!?":
        text = text.split(mark)[0]
    return text.strip()


def cards_of(corpus: dict) -> list[dict]:
    """The rule, in one place, so the test can call it without a store."""
    out = []
    for session in corpus["sessions"]:
        for turn in session["turns"]:
            if turn["role"] == "ivy" and len(turn["text"]) >= MIN_CHARS:
                out.append(turn)
    return out


def build(store: Path = STORE, corpus_path: Path = CORPUS) -> dict:
    corpus = json.loads(corpus_path.read_text())
    turns = [t for s in corpus["sessions"] for t in s["turns"]]
    cards = cards_of(corpus)
    store.parent.mkdir(parents=True, exist_ok=True)
    if store.exists():
        store.unlink()

    db = relate.connect(str(store))
    db.autocommit = False
    try:
        for t in turns:
            db.execute(
                "CREATE (:Turn {id:$id, role:$role, ts:$ts, text:$text})",
                {"id": t["id"], "role": t["role"], "ts": t["ts"], "text": t["text"]})
        for n, t in enumerate(cards, start=1):
            cid = f"c{n:03d}"
            db.execute(
                "CREATE (:Card {id:$id, text:$text, first_sentence:$first, status:'active', "
                "kind:'fact', ts:$ts, access:0, vec:$vec, turn:$turn})",
                {"id": cid, "text": t["text"], "first": first_sentence(t["text"]),
                 "ts": utc_ts(t["ts"]), "vec": hashvec(t["text"]), "turn": t["id"]})
            db.execute("MATCH (c:Card {id:$cid}), (t:Turn {id:$tid}) CREATE (c)-[:FROM]->(t)",
                       {"cid": cid, "tid": t["id"]})
        db.execute("CREATE FULLTEXT INDEX card_text FOR (c:Card) ON EACH [c.text]")
        db.execute("CREATE VECTOR INDEX card_vec FOR (c:Card) ON (c.vec) "
                   "OPTIONS {indexConfig: {`vector.dimensions`: 96, "
                   "`vector.similarity_function`: 'cosine'}}")
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
    return {"turns": len(turns), "cards": len(cards)}


if __name__ == "__main__":
    info = build()
    print(f"wrote {STORE.relative_to(ROOT)}: {info['turns']} turns, {info['cards']} cards")
