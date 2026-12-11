"""dialogue.json -> store/memory.rl.

Card rule: a Turn becomes a Card if it asserts something durable
(a fact, an event, or an instruction) and is not a bare acknowledgement.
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

CARD_TURNS = {
    # S01 — baseline facts / entity birth
    "t001": "moving next month. boxes everywhere. i hate it",
    "t003": "north side, by the canal. 12 min walk to the studio",
    "t004": "i have a dog. pepper. black standard poodle. he hates boxes",
    "t006": "he's 9. arthritic hip. he's fine, just slow on stairs",
    # S02 — fact later superseded
    "t009": "i'm off coffee. milk tea now. oolong, light milk, no sugar",
    "t012": "the shop by the canal does it right. the one with the green awning",
    # S03 — anchor event
    "t013": "pepper's not eating",
    "t016": "taking him to northgate tonight",
    "t019": "they're keeping him. stomach thing. they said he'll be ok",
    "t020": "i'm sitting in the car in the lot",
    # S04 — deadline + entity birth
    "t024": "interview at halcyon on the 14th",
    "t027": "design lead. i've been freelance four years",
    # S05 — locked-by-user instruction
    "t030": "my sister dana's staying with me for two weeks",
    "t032": "don't bring her up unless i do first. it's complicated",
    "t033": "she doesn't know about the job thing and i want to keep it that way",
    # S06 — supersede
    "t035": "interview moved. the 21st now",
    "t036": "their design director's out until then",
    # S07 — interview follow-up
    "t040": "i talked for 40 minutes about a project i hated",
    "t041": "they asked what i'd change about their product. i said the onboarding",
    "t044": "a week",
    # S08 — second supersede + recovery
    "t045": "back on jasmine. oolong was a phase",
    "t047": "pepper's walking normally again. stairs and everything",
}

# Which aspect of the world each fact states. The store is closed-world over
# exactly these fields: a question that names one and finds no card is a Gap.
CARD_ASPECTS = {
    "t001": "home.move_date",      # moving next month
    "t003": "home.location",       # north side, by the canal
    "t004": "pet.name",            # pepper, black standard poodle
    "t006": "pet.age",             # he's 9
    "t009": "drink.current",       # milk tea now. oolong
    "t012": "shop.tea",            # the shop by the canal
    "t013": "pet.health",          # pepper's not eating
    "t016": "pet.vet.place",       # taking him to northgate
    "t019": "pet.health",          # they're keeping him. stomach thing
    "t024": "job.interview.date",  # interview at halcyon on the 14th
    "t027": "job.role",            # design lead, four years freelance
    "t030": "sister.visit.duration",   # staying with me for two weeks
    "t032": "sister.boundary",         # don't bring her up unless i do
    "t033": "sister.job.knowledge",    # she doesn't know about the job
    "t035": "job.interview.date",  # moved. the 21st now
    "t036": "job.interview.reason",    # design director's out
    "t040": "job.interview.content",   # talked for 40 minutes
    "t041": "job.interview.content",   # they asked what i'd change
    "t044": "job.interview.followup",  # a week
    "t045": "drink.current",       # back on jasmine
    "t047": "pet.health",          # walking normally again
}

LOCKED = {"c013"}
# Seeded relations only. `c007 -> c022` is deliberately absent: it is written
# at runtime by `python run.py supersede c007 c022`, so the demo shows a
# relation created by the program and surviving a restart.
SUPERSEDED = {"c011": "c016", "c005": "c021"}

ENTITIES = {
    # speakers ("ivy", "sol") are Turn roles, not entities: an entity is
    # something a card can mention, and every entity here has a MENTIONS edge
    "e_pepper": ("pepper", "animal"),
    "e_dana": ("dana", "person"),
    "e_northgate": ("northgate", "place"),
    "e_halcyon": ("halcyon", "org"),
    "e_canal": ("canal", "place"),
    "e_studio": ("studio", "org"),
}

SUMMARIES = {
    # id: (period end, digest, covered active cards)
    "s01": ("2026-09-27T23:59:59+08:00",
            "moved north side by canal",
            ["c001", "c002", "c003", "c004", "c008", "c009", "c010"]),
    "s02": ("2026-10-21T23:59:59+08:00",
            "interview moved to the 21st",
            ["c016", "c017", "c018", "c019", "c020"]),
    "s03": ("2026-10-29T23:59:59+08:00",
            "jasmine; pepper walking; cat",
            ["c021", "c022"]),
}

MENTIONS = {
    "c002": ["e_canal", "e_studio"], "c006": ["e_canal"],
    "c003": ["e_pepper"], "c004": ["e_pepper"],
    "c007": ["e_pepper"], "c008": ["e_pepper", "e_northgate"],
    "c009": ["e_pepper", "e_northgate"], "c010": ["e_northgate"],
    "c011": ["e_halcyon"], "c012": ["e_halcyon"],
    "c013": ["e_dana"], "c014": ["e_dana"], "c015": ["e_dana", "e_halcyon"],
    "c016": ["e_halcyon"], "c017": ["e_halcyon"],
}


def utc_ts(value: str) -> str:
    return datetime.fromisoformat(value).astimezone(timezone.utc).isoformat()


def first_sentence(text: str) -> str:
    for mark in ".!?":
        text = text.split(mark)[0]
    return text.strip()


def main(target=None, force=False):
    dialogue = json.loads((ROOT / "seed" / "dialogue.json").read_text())
    turns = [t for s in dialogue["sessions"] for t in s["turns"]]
    db_path = Path(target) if target else ROOT / "store" / "memory.rl"
    if target is None and db_path.exists() and not force:
        raise SystemExit(
            "seed/load: refusing to overwrite the committed store — every rebuild\n"
            "  produces a different file hash, so docs that pin it would go stale.\n"
            "  Build a copy instead:  python seed/load.py /tmp/try.rl\n"
            "  Or rebuild it on purpose:  python seed/load.py --force")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        import shutil
        if db_path.is_dir():
            shutil.rmtree(db_path)
        else:
            db_path.unlink()

    db = relate.connect(str(db_path))
    db.autocommit = False
    try:
        for t in turns:
            db.execute(
                "CREATE (:Turn {id:$id, role:$role, ts:$ts, text:$text})",
                {"id": t["id"], "role": t["role"], "ts": t["ts"], "text": t["text"]},
            )

        card_ids = {}
        for n, turn_id in enumerate(sorted(CARD_TURNS), start=1):
            cid = f"c{n:03d}"
            card_ids[turn_id] = cid
            status = "locked" if cid in LOCKED else (
                "superseded" if cid in SUPERSEDED else "active"
            )
            text = CARD_TURNS[turn_id]
            db.execute(
                "CREATE (:Card {id:$id, text:$text, first_sentence:$first, status:$status, "
                "kind:'fact', ts:$ts, access:0, vec:$vec, aspect:$aspect})",
                {"id": cid, "text": text, "first": first_sentence(text),
                 "status": status, "ts": utc_ts(next(t["ts"] for t in turns
                                                   if t["id"] == turn_id)),
                 "vec": hashvec(text), "aspect": CARD_ASPECTS.get(turn_id)},
            )
            db.execute(
                "MATCH (c:Card {id:$cid}), (t:Turn {id:$tid}) CREATE (c)-[:FROM]->(t)",
                {"cid": cid, "tid": turn_id},
            )

        for sid, (ts, text, members) in SUMMARIES.items():
            db.execute(
                "CREATE (:Card {id:$id, text:$text, first_sentence:$first, "
                "status:'active', kind:'summary', ts:$ts, access:0, vec:$vec, aspect:null})",
                {"id": sid, "text": text, "first": first_sentence(text),
                 "ts": utc_ts(ts), "vec": hashvec(text)},
            )
            for cid in members:
                db.execute(
                    "MATCH (s:Card {id:$sid}), (m:Card {id:$cid}) "
                    "CREATE (s)-[:SUMMARIZES]->(m) SET m.status = 'demoted'",
                    {"sid": sid, "cid": cid},
                )

        for eid, (name, kind) in ENTITIES.items():
            db.execute(
                "CREATE (:Entity {id:$id, name:$name, kind:$kind})",
                {"id": eid, "name": name, "kind": kind},
            )

        for cid, entities in MENTIONS.items():
            for eid in entities:
                db.execute(
                    "MATCH (c:Card {id:$cid}), (e:Entity {id:$eid}) "
                    "CREATE (c)-[:MENTIONS]->(e)",
                    {"cid": cid, "eid": eid},
                )

        for old, new in SUPERSEDED.items():
            # `since` is when the successor took over: the successor's own ts.
            # Without it a replay of an earlier date would see the correction
            # before it was made.
            db.execute(
                "MATCH (a:Card {id:$old}), (b:Card {id:$new}) "
                "CREATE (a)-[:SUPERSEDED_BY {since:$since}]->(b)",
                {"old": old, "new": new,
                 "since": utc_ts(next(t["ts"] for t in turns if t["id"] ==
                                      next(k for k, v in card_ids.items() if v == new)))},
            )

        db.execute(
            "CREATE FULLTEXT INDEX card_text FOR (c:Card) ON EACH [c.text]"
        )
        db.execute(
            "CREATE VECTOR INDEX card_vec FOR (c:Card) ON (c.vec) "
            "OPTIONS {indexConfig: {`vector.dimensions`: 96, "
            "`vector.similarity_function`: 'cosine'}}"
        )
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

    # Persist one Query + Metric + edges per session so ledger has a timeline
    # on a fresh clone, before anyone runs a write command. No pulls: nothing
    # in the dialogue opens a detail, so every Card.access starts at 0.
    import run
    run.session_series(db_path, write=True)

    print(f"wrote {db_path}: {len(turns)} turns, "
          f"{len(CARD_TURNS) + len(SUMMARIES)} cards, {len(ENTITIES)} entities")


if __name__ == "__main__":
    _args = [a for a in sys.argv[1:] if a != "--force"]
    main(_args[0] if _args else None, force="--force" in sys.argv[1:])
