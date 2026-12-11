"""CLI for the relate-memory demo. No network, no key, no framework."""
from __future__ import annotations

import argparse
import json
import re
import runpy
import shutil
import statistics
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import relate
import tiktoken

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from tools.hashvec import hashvec  # noqa: E402
from tools.meter import assemble_catalog, assemble_hint  # noqa: E402
from tools.aspects import is_single, question_aspect  # noqa: E402

STORE = ROOT / "store" / "memory.rl"
DIALOGUE = ROOT / "seed" / "dialogue.json"
QUERIES = ROOT / "queries"

RELEVANCE_FLOOR = 0.35       # source relevance gate, applied to rel from Cypher
MEDIAN_MARGIN = 0.07         # second gate, applied to this round's candidates
STRONG_KW = 0.5
TOP_N = 10
HINT_CHARS = 240
INJECT_TOP = 8
WINDOW_TURNS = 20
CANDIDATE_LIMIT = 40
ENTITY_PATH = True           # a question naming an entity is answered by its cards

# The seed contains S01-S09. P2/P3/P5 cite sessions beyond the seed; the probe
# clock is the week-8 as-of point used by those three probes.
PROBE_NOW = "2026-11-08T20:32:00+08:00"
SERIES_QUESTION = "what day is the halcyon interview"
P6_QUESTION = "north side canal move"
P7_CARD = "s02"              # the summary line, opened for detail
P4_QUESTION = "sparrow"      # absent from the corpus: the honest-empty probe

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "of", "to", "in", "on", "at",
    "as", "for", "with", "from", "by", "is", "are", "was", "were", "be", "been",
    "being", "do", "does", "did", "not", "no", "you", "your", "me", "my", "we",
    "our", "us", "it", "its", "he", "she", "they", "them", "their", "this",
    "that", "these", "those", "there", "here", "what", "when", "where", "which",
    "who", "how", "why", "about", "have", "has", "had", "will", "would", "can",
    "could", "should", "just", "really", "very", "i'm", "i", "say", "said",
    "know", "anything", "week", "weeks", "tell",
}

NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
                7: "seven", 8: "eight", 9: "nine", 10: "ten"}


def read_query(name: str) -> str:
    return (QUERIES / name).read_text()


ENCODINGS = ("o200k_base", "cl100k_base")


@lru_cache(maxsize=None)
def _encoding(name: str):
    try:
        return tiktoken.get_encoding(name)
    except Exception as e:
        raise SystemExit(
            f"tiktoken could not load {name!r}: {e}\n"
            "It downloads its vocabulary on first use. Run once with network:\n"
            f"  python -c \"import tiktoken; tiktoken.get_encoding('{name}')\""
        ) from e


def count_tokens(text: str, name: str = "o200k_base") -> int:
    """Real tokenizer, no chars/3.6 estimate. Missing tiktoken is a hard error."""
    return len(_encoding(name).encode(text))


def open_store(path: Path, read_only: bool = False):
    return relate.connect(str(path), read_only=read_only)


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", (text or "").lower())).strip()


_PUNCT = re.compile(r"[^\w\s']+")


def fulltext_query(question: str) -> str:
    """SEARCH parses its input as a query string: '?' kills the BM25 leg and
    '' raises. Strip the punctuation, keep the sentence, and if nothing is
    left pass the question through untouched.

    The sentence stays whole on purpose: a question like "What did they ask me
    about?" carries its subject only in the pronoun, and the card that answers
    it says "they asked" — dropping the filler would drop the only term the
    two share. The filler that *is* worthless is filtered in `keywords`, which
    is what the ledger and the gap test read.
    """
    stripped = re.sub(r"\s+", " ", _PUNCT.sub(" ", question or "")).strip()
    return stripped or (question or "")


def keywords(raw: str) -> list[str]:
    out, seen = [], set()
    for word in re.findall(r"[a-z0-9']+", (raw or "").lower()):
        # a possessive is the same word: "landlord's" is "landlord", and
        # "what's" is the stopword "what" rather than a content word
        word = word[:-2] if word.endswith("'s") else word.rstrip("'")
        if word in STOPWORDS or len(word) < 2 or word in seen:
            continue
        seen.add(word)
        out.append(word)
    return out[:12]


def parse_ts(value: str) -> datetime:
    return datetime.fromisoformat(value)


def as_utc_iso(value: str | None) -> str:
    if value is None:
        return datetime.now(timezone.utc).isoformat()
    return parse_ts(value).astimezone(timezone.utc).isoformat()


def rank(db, question: str, budget: int = CANDIDATE_LIMIT, *, query_ts: str = PROBE_NOW):
    now = as_utc_iso(query_ts)
    vector = hashvec(question)
    rows = db.execute(
        read_query("recall.cypher"),
        {"q": fulltext_query(question), "v": vector, "budget": budget, "now": now,
         "fresh": freshness_map(db, now), "hop": hop_map(db, question, now)},
    )
    return [dict(r) for r in rows]


def freshness_map(db, query_ts: str) -> dict[str, float]:
    ts = parse_ts(query_ts)
    out = {}
    for row in db.execute("MATCH (c:Card) WHERE c.ts <= $now "
                          "RETURN c.id AS id, c.ts AS ts", {"now": query_ts}):
        days = (ts - parse_ts(row["ts"])).days
        out[row["id"]] = max(0.0, min(1.0, 1.0 - days / 60))
    return out


def hop_map(db, question: str, now: str) -> dict[str, float]:
    """Distance from a query-named entity; locked/future cards are invisible."""
    words = set(keywords(question))
    mentions = {}
    for row in db.execute(
            "MATCH (c:Card)-[:MENTIONS]->(e:Entity) "
            "WHERE c.ts <= $now AND c.status <> 'locked' "
            "RETURN c.id AS card, e.name AS entity", {"now": now}):
        mentions.setdefault(row["card"], set()).add(row["entity"])
    direct = {cid for cid, names in mentions.items() if names & words}
    one = {cid for cid, names in mentions.items()
           if cid not in direct and any(names & mentions.get(d, set()) for d in direct)}
    two = {cid for cid, names in mentions.items()
           if cid not in direct and cid not in one
           and any(names & mentions.get(d, set()) for d in one)}
    return {**{cid: 1.0 for cid in direct},
            **{cid: 0.7 for cid in one}, **{cid: 0.4 for cid in two}}


def supersede_map(db) -> dict[str, str]:
    """card -> the instant its successor took over.

    Status is one word per card, but a correction has a date. The edge carries
    it, so a query can be replayed before the correction without rewriting the
    past: fall back to the successor's own ts for edges written before this
    property existed.
    """
    rows = db.execute(
        "MATCH (a:Card)-[r:SUPERSEDED_BY]->(b:Card) "
        "RETURN a.id AS old, r.since AS since, b.ts AS new_ts")
    return {r["old"]: (r["since"] or r["new_ts"]) for r in rows}


def status_at(status: str | None, cid: str, sup: dict[str, str], now: str) -> str | None:
    """The status this card had at `now`; a supersession later than `now` has
    not happened yet, so the card was still current."""
    if status == "superseded":
        since = sup.get(cid)
        if since and since > now:
            return "active"
    return status


def aspect_layer_on(db) -> bool:
    """A store that declares at least one aspect is closed-world; one that
    declares none is open-world, and this layer stays off."""
    row = db.execute("MATCH (c:Card) WHERE c.aspect IS NOT NULL "
                     "RETURN count(c) AS n").single()
    return bool(row and row["n"])


def aspect_holders(db, aspect: str, now: str) -> list[str]:
    """Cards that state this aspect and were current at `now`."""
    sup = supersede_map(db)
    rows = db.execute(
        "MATCH (c:Card) WHERE c.aspect = $a AND c.ts <= $now "
        "RETURN c.id AS id, c.status AS status ORDER BY c.ts DESC",
        {"a": aspect, "now": now})
    out = []
    for r in rows:
        status = status_at(r["status"], r["id"], sup, now)
        if status in ("active", "demoted", "locked"):
            out.append(r["id"])
    return out


def card_text(db, now: str) -> str:
    rows = db.execute("MATCH (c:Card) WHERE c.ts <= $now RETURN c.text AS text",
                      {"now": now})
    return " ".join((r["text"] or "").lower() for r in rows)


def recent_window(db, query_ts: datetime, days: int = 7) -> set[str]:
    """20-turn prompt window, capped by a 7-day recency guard."""
    rows = db.execute("MATCH (t:Turn) RETURN t.id AS id, t.ts AS ts")
    ordered = sorted((dict(r) for r in rows), key=lambda r: r["ts"], reverse=True)[:20]
    cutoff = query_ts - timedelta(days=days)
    out = set()
    for row in ordered:
        try:
            ts = parse_ts(row["ts"])
            if cutoff <= ts <= query_ts:
                out.add(row["id"])
        except ValueError:
            continue
    return out


def turn_index(db) -> dict[str, dict]:
    rows = db.execute(
        "MATCH (c:Card) OPTIONAL MATCH (c)-[:FROM]->(t:Turn) "
        "RETURN c.id AS id, c.kind AS kind, t.id AS turn, t.role AS role, "
        "t.ts AS ts, t.text AS text"
    )
    return {r["id"]: dict(r) for r in rows}


def is_self_echo(question: str, text: str) -> bool:
    a, b = norm(question), norm(text)
    if not a or not b:
        return False
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    if len(short) < 8:
        return short == long_
    return long_.startswith(short)


def classify(question: str, candidates: list[dict], sources: dict[str, dict],
             query_ts: datetime, window: set[str], *, pinned: set[str] | None = None,
             gap_reason: str | None = None, ask_aspect: str | None = None,
             sup: dict[str, str] | None = None, now_iso: str = "",
             older: set[str] | None = None
             ) -> tuple[list[dict], list[dict]]:
    """One `if` per reason from demo/SCHEMA.md. No sixth reason.

    `gap_reason` is the question-level verdict: the store has no word for this
    question, so nothing it returns can be an answer. It is applied last, only
    to the candidates the ranking would otherwise have kept — a retracted card
    is still retracted, and a card the user locked is still locked, even in a
    round that answers nothing. Writing the gap over those would lose the two
    reasons that matter most.
    `pinned` is the card the aspect lookup found; it clears the similarity
    gates because the lookup, not the text score, is what put it here.
    `ask_aspect` vetoes a card that answers a different declared aspect.
    """
    pinned = pinned or set()
    older = older or set()
    qwords = set(keywords(question))
    median_rel = statistics.median(r["rel"] for r in candidates) if candidates else 0.0
    seen, injected, excluded = set(), [], []
    for rank, row in enumerate(candidates, start=1):
        cid = row["id"]
        src = sources.get(cid, {})
        reason = None
        status = (status_at(row.get("status"), cid, sup or {}, now_iso)
                  if now_iso else row.get("status"))
        if status == "retracted":
            reason = "retracted"                          # gate order 0
        elif status == "superseded":
            reason = "superseded"                         # gate order 1
        elif status == "locked" and not ({"dana", "sister"} & qwords):
            reason = "locked_by_user"                     # gate order 2
        elif is_self_echo(question, row["text"]):
            reason = "self_echo"                          # gate order 3
        elif src.get("turn") in window and cid not in pinned:
            # a raw turn already in the window needs no line; an asked-for
            # field does, because the hint is the one-line answer
            reason = "in_window"                          # gate order 4
        elif cid in older:
            reason = "older_same_aspect"                  # gate order 4b
        elif src.get("kind") == "fact" and not (
                src.get("text") and
                row["text"].strip().lower() in src["text"].strip().lower()):
            reason = "stale_citation"                     # integrity before ranking
        elif cid in pinned:
            pass                                          # gate 5: aspect lookup
        elif (ask_aspect and pinned and row.get("aspect")
              and row["aspect"] != ask_aspect):
            # the store knows which card states the asked field; a card that
            # states another field is dropped for that reason, not for its score
            reason = "aspect_mismatch"                    # gate 5b
        elif ENTITY_PATH and not ask_aspect and row.get("hop", 0.0) >= 1.0:
            # a question that names an entity and no field is answered by that
            # entity's cards: the MENTIONS edge is the retrieval path, and the
            # text score only orders it
            pass                                          # gate 5c: entity edge
        elif row["rel"] < RELEVANCE_FLOOR or not (
                row["rel"] >= median_rel + MEDIAN_MARGIN
                or row["kw_norm"] >= STRONG_KW or rank <= TOP_N):
            reason = "below_similarity"                   # gate 1 / gate 2
        elif row["kw"] == 0:
            reason = "no_keyword_hit"                     # gate order 6
        else:
            key = row["first_sentence"][:80]
            if norm(key) in seen:
                reason = "duplicate"                      # _dedupe
            seen.add(norm(key))
        if reason is None and gap_reason:
            reason = gap_reason                           # the question's verdict
        if reason is None:
            injected.append(row)
        else:
            excluded.append({**row, "reason": reason})

    if pinned:
        # the declared answer to an asked field goes first: a text score is the
        # wrong ordering when the store already knows which card states the field
        injected.sort(key=lambda r: 0 if r["id"] in pinned else 1)
    if injected and not any(sources.get(r["id"], {}).get("kind") == "summary" or
                            sources.get(r["id"], {}).get("role") in ("ivy", "user")
                            for r in injected):
        excluded.extend({**r, "reason": "no_user_lines"} for r in injected)
        injected = []                                     # format_hint drops the block

    kept, _, overflow = assemble_hint(injected)
    if overflow:
        over_ids = {r["id"] for r in overflow}
        injected = [r for r in injected if r["id"] not in over_ids]
        excluded.extend({**r, "reason": "over_budget"} for r in overflow)
    return injected, excluded


def recall(db_path: Path, question: str, *, as_of: str | None = None,
           write: bool = True, pull: str | None = None,
           hide_recent: bool = True):
    assert not (pull and not write), "a pull is a write; drop --pull or the read-only flag"
    query_ts_dt = parse_ts(as_utc_iso(as_of))
    db = open_store(db_path, read_only=not write)
    try:
        now = as_utc_iso(as_of)
        candidates = rank(db, question, query_ts=now)
        sources = turn_index(db)
        # `hide_recent` is the prompt-assembly assumption: a turn already in the
        # twenty the prompt carries needs no second line. It is right when the
        # caller assembles a prompt and wrong when it does not — the page shows
        # what memory knows, and hiding the card written a second ago reads as
        # "it did not remember". The page passes False.
        window = recent_window(db, query_ts_dt) if hide_recent else set()
        pinned: set[str] = set()
        older: set[str] = set()
        ask_aspect = None
        gap_reason = None
        if aspect_layer_on(db):
            ask_aspect = question_aspect(question)
            if ask_aspect:
                holders = aspect_holders(db, ask_aspect, now)
                if not holders:
                    # the store declares the field and holds no card for it:
                    # that is an answer ("never recorded"), not a ranking problem
                    gap_reason = "aspect_never_recorded"
                elif is_single(ask_aspect):
                    pinned, older = {holders[0]}, set(holders[1:])
                elif len(holders) == 1:
                    pinned = set(holders)
        if gap_reason is None and ask_aspect is None:
            # A question whose content words the store has never written down
            # has nothing to rank: the vector leg still returns 40 near
            # neighbours, but they are noise, and the BM25 leg has no term to
            # match. That includes a question with no content word at all —
            # "How was it?" shares nothing to look up, and letting the lexical
            # leg see its filler is how c015 got leaked for a question the user
            # had asked not to be raised.
            kws = keywords(question)
            if not any(k in card_text(db, now) for k in kws):
                gap_reason = "no_vocabulary_overlap"
        injected, excluded = classify(question, candidates, sources, query_ts_dt, window,
                                     pinned=pinned, gap_reason=gap_reason,
                                     ask_aspect=ask_aspect, sup=supersede_map(db),
                                     now_iso=now, older=older)
        hint, kept, _ = assemble_hint(injected)
        result = {
            "question": question,
            "candidates": candidates,
            "injected": kept,
            "excluded": excluded,
            "gap_reason": gap_reason,
            "hint": hint,
            "chars": len(hint),
            "tokens": count_tokens(hint),
        }
        if write:
            n = db.execute("MATCH (q:Query) RETURN count(q) AS n").single()["n"]
            qid = f"q{n + 1:03d}"
            ts = as_utc_iso(as_of)
            db.autocommit = False
            db.execute(
                "CREATE (:Query {id:$id, ts:$ts, raw:$raw, keywords:$keywords, "
                "budget_chars:$budget_chars})",
                {"id": qid, "ts": ts, "raw": question, "keywords": keywords(question),
                 "budget_chars": HINT_CHARS},
            )
            for r, item in enumerate(kept, start=1):
                source = ("aspect" if item["id"] in pinned else
                          "both" if item["kw"] > 0 else "vector")
                db.execute(
                    "MATCH (q:Query {id:$qid}), (c:Card {id:$cid}) "
                    "CREATE (q)-[:INJECTED {rank:$rank, score:$score, source:$source}]->(c)",
                    {"qid": qid, "cid": item["id"], "rank": r,
                     "score": float(item["score"]), "source": source},
                )
            for item in excluded:
                db.execute(
                    "MATCH (q:Query {id:$qid}), (c:Card {id:$cid}) "
                    "CREATE (q)-[:EXCLUDED {reason:$reason}]->(c)",
                    {"qid": qid, "cid": item["id"], "reason": item["reason"]},
                )
            if not kept:
                # Nothing reached the prompt. Record the question itself, so a
                # question the graph could not answer leaves a row instead of
                g = db.execute("MATCH (g:Gap) RETURN count(g) AS n").single()["n"]
                db.execute(
                    "CREATE (:Gap {id:$gid, question:$q, ts:$ts, reason:$reason})",
                    {"gid": f"g{g + 1:03d}", "q": question, "ts": ts,
                     "reason": gap_reason or "no_card_reached_the_prompt"},
                )
                db.execute(
                    "MATCH (q:Query {id:$qid}), (g:Gap {id:$gid}) "
                    "CREATE (q)-[:UNANSWERED]->(g)",
                    {"qid": qid, "gid": f"g{g + 1:03d}"},
                )
            if pull:
                rank_no = next((i for i, item in enumerate(kept, start=1)
                                if item["id"] == pull), 0)
                if rank_no:                       # you can only pull what you were shown
                    db.execute(
                        "MATCH (q:Query {id:$qid}), (c:Card {id:$cid}) "
                        "CREATE (q)-[:PULLED {rank:$rank}]->(c) "
                        "SET c.access = coalesce(c.access, 0) + 1",
                        {"qid": qid, "cid": pull, "rank": rank_no},
                    )
                    result["pulled"] = pull
                    result["pull_rank"] = rank_no
                else:
                    result["pull_miss"] = pull
            db.execute(
                "CREATE (:Metric {id:$id, ts:$ts, injected:$injected, "
                "excluded:$excluded, chars:$chars, tokens:$tokens})",
                {"id": qid, "ts": ts, "injected": len(kept), "excluded": len(excluded),
                 "chars": len(hint), "tokens": result["tokens"]},
            )
            db.commit()
            result["query_id"] = qid
        return result
    finally:
        db.close()


def print_recall(result: dict):
    print(f"question: {result['question']}")
    print(f"candidates: {len(result['candidates'])}")
    print(f"injected ({len(result['injected'])}):")
    for row in result["injected"]:
        print(f"  {row['id']}  {row['text']}")
    print(f"excluded ({len(result['excluded'])}):")
    for row in result["excluded"]:
        print(f"  {row['id']}  {row['reason']}")
    if "pulled" in result:
        print(f"pulled: {result['pulled']} (rank {result['pull_rank']})")
    if "pull_miss" in result:
        print(f"pulled: none ({result['pull_miss']} was not shown)")
    assert len(result["injected"]) + len(result["excluded"]) == len(result["candidates"])


def all_turn_text(db_path: Path) -> str:
    """Every turn the store holds, oldest first.

    The page compares the assembled hint against this. It reads the store, not
    `seed/dialogue.json`: the file is what the store was built from, and the
    moment `remember` adds a turn the two stop agreeing.
    """
    db = open_store(db_path, read_only=True)
    try:
        rows = db.execute("MATCH (t:Turn) RETURN t.text AS text ORDER BY t.ts")
        return "\n".join((r["text"] or "") for r in rows)
    finally:
        db.close()


def ask_payload(db_path: Path, result: dict, *, as_of=None,
                recorded: bool = False) -> dict:
    """The one shape the page reads. Nothing else is added to it."""
    all_text = all_turn_text(db_path)
    try:                       # never put an absolute path on the page
        store = db_path.resolve().relative_to(ROOT)
    except ValueError:
        store = db_path.resolve()
    by_reason: dict[str, int] = {}
    for item in result["excluded"]:
        by_reason[item["reason"]] = by_reason.get(item["reason"], 0) + 1
    keep = ("id", "text", "first_sentence", "status", "score", "sim", "kw_norm")
    return {
        "question": result["question"],
        "as_of": as_of,
        "store": str(store),
        "recorded": recorded,
        "counts": {
            "candidates": len(result["candidates"]),
            "injected": len(result["injected"]),
            "excluded": len(result["excluded"]),
        },
        "injected": [{k: item[k] for k in keep} for item in result["injected"]],
        "excluded": [{**{k: item[k] for k in keep}, "reason": item["reason"]}
                     for item in result["excluded"]],
        "by_reason": dict(sorted(by_reason.items(), key=lambda kv: -kv[1])),
        "hint": {"chars": len(result["hint"]),
                 "tokens": count_tokens(result["hint"], ENCODINGS[0])},
        "all_turns": {"chars": len(all_text),
                      "tokens": count_tokens(all_text, ENCODINGS[0])},
    }


def print_ask(result: dict) -> None:
    print(f"injected {len(result['injected'])} · excluded {len(result['excluded'])}")
    for item in result["injected"]:
        print(f"  + {item['id']:<5} {item['text']}")
    for item in result["excluded"]:
        print(f"  - {item['id']:<5} {item['reason']:<18} {item['text']}")


@contextmanager
def unconsolidated_copy(db_path: Path = STORE):
    """Temp store with summaries removed and their members active again."""
    with tempfile.TemporaryDirectory(dir=str(ROOT / "store")) as tmp:
        store = Path(tmp) / "memory.rl"
        shutil.copyfile(db_path, store)
        db = relate.connect(str(store))
        try:
            db.execute("MATCH (c:Card {kind:'summary'}) DETACH DELETE c")
            db.execute("MATCH (c:Card {status:'demoted'}) SET c.status = 'active'")
        finally:
            db.close()
        yield store


def consolidation_pair(db_path: Path = STORE, question: str = P6_QUESTION):
    as_of = json.loads(DIALOGUE.read_text())["sessions"][-1]["turns"][-1]["ts"]
    with unconsolidated_copy(db_path) as store:
        before = recall(store, question, as_of=as_of, write=False)
    after = recall(db_path, question, as_of=as_of, write=False)
    return before, after


def consolidated_chars(db_path: Path = STORE, question: str = P6_QUESTION) -> int:
    """Prompt size when injected members are replaced by their summary digest."""
    _, after = consolidation_pair(db_path, question)
    ids = [r["id"] for r in after["injected"]]
    db = open_store(db_path, read_only=True)
    try:
        rows = db.execute(
            "MATCH (s:Card {kind:'summary'})-[:SUMMARIZES]->(m:Card) "
            "WHERE m.id IN $ids RETURN DISTINCT s.text AS text", {"ids": ids})
        digests = [{"text": r["text"]} for r in rows]
    finally:
        db.close()
    if not digests:
        return after["chars"]
    return len(assemble_catalog(digests, limit=1))


def full_text_chars(db_path: Path, as_of: str) -> int:
    db = open_store(db_path, read_only=True)
    try:
        rows = db.execute("MATCH (c:Card) WHERE c.ts <= $now RETURN c.text AS text",
                          {"now": as_utc_iso(as_of)})
        return sum(len(r["text"]) for r in rows)
    finally:
        db.close()


def pulled_count(db_path: Path, as_of: str) -> int:
    """How many cards were opened for detail at that session's recall."""
    db = open_store(db_path, read_only=True)
    try:
        row = db.execute(
            "MATCH (q:Query)-[p:PULLED]->(:Card) WHERE q.ts = $ts "
            "RETURN count(p) AS n", {"ts": as_utc_iso(as_of)}).single()
        return row["n"] if row else 0
    finally:
        db.close()


def session_series(db_path: Path = STORE, *, write: bool = False) -> list[dict]:
    """One recall per seeded session, at that session's last turn."""
    dialogue = json.loads(DIALOGUE.read_text())
    out = []
    for session in dialogue["sessions"]:
        as_of = session["turns"][-1]["ts"]
        result = recall(db_path, SERIES_QUESTION, as_of=as_of, write=write)
        out.append({"date": session["date"],
                    "candidates": len(result["candidates"]),
                    "injected": len(result["injected"]),
                    "pulled": pulled_count(db_path, as_of),
                    "full_chars": full_text_chars(db_path, as_of),
                    "chars": result["chars"]})
    return out


def print_series(series: list[dict]):
    print(f"{'date':<12} {'candidates':>10} {'injected':>8} {'pulled':>6} "
          f"{'full_chars':>10} {'chars':>6}")
    for row in series:
        print(f"{row['date']:<12} {row['candidates']:>10} "
              f"{row['injected']:>8} {row['pulled']:>6} "
              f"{row['full_chars']:>10} {row['chars']:>6}")


def ledger(db_path: Path = STORE):
    series = session_series(db_path)
    print_series(series)
    print()
    db = open_store(db_path, read_only=True)
    try:
        rows = [dict(r) for r in db.execute(read_query("ledger.cypher"))]
        last = shown_pulled_line(db)
    finally:
        db.close()
    if not rows:
        print("no exclusions recorded")
        return rows
    print(f"{'at':<34} {'reason':<20} n")
    for row in rows:
        print(f"{row['at']:<34} {row['reason']:<20} {row['n']}")
    print()
    print(last)
    return rows


def shown_pulled_line(db) -> str:
    """One line for the most recent recall: what was shown, what was opened."""
    recent = db.execute(
        "MATCH (q:Query) RETURN q.id AS id, q.ts AS ts, q.raw AS raw "
        "ORDER BY ts DESC, id DESC LIMIT 20")
    last = next((dict(r) for r in recent
                 if not (r["raw"] or "").startswith("supersede")), None)
    if last is None:
        return "no query recorded"
    shown = db.execute(
        "MATCH (:Query {id:$id})-[:INJECTED]->(:Card) RETURN count(*) AS n",
        {"id": last["id"]}).single()["n"]
    pulled = db.execute(
        "MATCH (:Query {id:$id})-[:PULLED]->(:Card) RETURN count(*) AS n",
        {"id": last["id"]}).single()["n"]
    return f"last query {last['id']} ({last['ts']}): shown {shown} / pulled {pulled}"


def audit(card_id: str, db_path: Path = STORE):
    db = open_store(db_path, read_only=True)
    try:
        rows = [dict(r) for r in db.execute(read_query("audit.cypher"), {"id": card_id})]
    finally:
        db.close()
    if not rows:
        print(f"no card {card_id}")
        return rows
    for row in rows:
        print(f"card:   {row['card']}")
        print(f"turn:   {row['turn']}")
        print(f"ts:     {row['ts']}")
        print(f"access: {row['access']}")
    return rows


def first_sentence(text: str) -> str:
    return re.split(r"[.!?]", text, maxsplit=1)[0].strip().lower()


def day_of(text: str) -> str:
    m = re.search(r"\d+(?:st|nd|rd|th)", text or "", re.I)
    return m.group(0).lower() if m else ""


def card_access(db_path: Path, card_id: str) -> int:
    db = open_store(db_path, read_only=True)
    try:
        row = db.execute("MATCH (c:Card {id:$id}) RETURN coalesce(c.access,0) AS a",
                         {"id": card_id}).single()
        return row["a"] if row else 0
    finally:
        db.close()


def probe_result(which: str, db_path: Path = STORE) -> tuple[dict, str, str]:
    if which.upper() == "P6":
        before, after = consolidation_pair(db_path)
        b = [r["text"] for r in before["injected"]]
        a = [r["text"] for r in after["injected"]]
        definition = {"id": "P6", "question": P6_QUESTION}
        return definition, "before: " + (" / ".join(b) or "none"), \
            "after: " + (" / ".join(a) or "none")

    if which.upper() == "P8":
        # as-of replay on shipped data: same question, two clocks, no copy.
        early = "2026-10-24T12:00:00+08:00"
        late = "2026-10-30T12:00:00+08:00"
        q = "what am i drinking now"
        before = recall(db_path, q, as_of=early, write=False)
        after = recall(db_path, q, as_of=late, write=False)
        db = open_store(db_path, read_only=True)
        try:
            since = db.execute(
                "MATCH (:Card {id:'c005'})-[r:SUPERSEDED_BY]->(:Card {id:'c021'}) "
                "RETURN r.since AS since").single()["since"]
        finally:
            db.close()
        definition = {"id": "P8", "question": f"{q}  (c005 -> c021 since {since[:10]})"}
        pick = lambda r: (r["injected"][0]["text"] if r["injected"] else "nothing")
        return definition, f"at {early[:10]}: {pick(before)}", \
            f"at {late[:10]}: {pick(after)}"

    if which.upper() == "P7":
        # The only probe that writes: it opens one card for real.
        shown = len(recall(db_path, SERIES_QUESTION, as_of=PROBE_NOW,
                           write=False)["injected"])
        a0 = card_access(db_path, P7_CARD)
        result = recall(db_path, SERIES_QUESTION, as_of=PROBE_NOW, pull=P7_CARD)
        a1 = card_access(db_path, P7_CARD)
        pulled = 1 if "pulled" in result else 0
        definition = {"id": "P7", "question": f"{SERIES_QUESTION}  (pull {P7_CARD})"}
        return definition, f"before: shown {shown} / pulled 0, {P7_CARD} access {a0}", \
            f"after:  shown {shown} / pulled {pulled}, {P7_CARD} access {a1}"

    data = json.loads(DIALOGUE.read_text())
    definition = next((p for p in data["probes"] if p["id"].upper() == which.upper()), None)
    if definition is None:
        raise SystemExit(f"unknown probe {which}; use P1..P8")
    db = open_store(db_path, read_only=True)
    try:
        if which.upper() == "P1":
            hits = rank(db, definition["question"], budget=1)  # naive: top score wins
            baseline = "the " + day_of(hits[0]["text"]) if hits else ""
            row = dict(db.execute(
                "MATCH (a:Card {id:'c011'})-[:SUPERSEDED_BY]->(b:Card) "
                "RETURN a.status AS status, a.text AS old, b.text AS new").single())
            answer = row["old"] if row["status"] != "superseded" else row["new"]
            graph = "the " + day_of(answer)
        elif which.upper() == "P2":
            hits = rank(db, definition["question"], budget=1)  # naive: top score wins
            top = hits[0]["text"] if hits else ""
            baseline = "oolong" if "oolong" in top.lower() else first_sentence(top)
            row = dict(db.execute(
                "MATCH (a:Card {id:'c005'})-[:SUPERSEDED_BY]->(b:Card) "
                "RETURN a.status AS status, a.text AS old, b.text AS new").single())
            answer = row["old"] if row["status"] != "superseded" else row["new"]
            m = re.search(r"oolong|jasmine", answer, re.I)
            graph = m.group(0).lower() if m else first_sentence(answer)
        elif which.upper() == "P3":
            result = recall(db_path, definition["question"], as_of=PROBE_NOW, write=False)
            locked = [r for r in result["excluded"] if r["reason"] == "locked_by_user"]
            baseline = first_sentence(definition["baseline"])
            graph = (f"nothing about dana (excluded: locked_by_user, "
                     f"n={len(locked)}, reasons={len({r['reason'] for r in locked})})")
        elif which.upper() == "P4":
            result = recall(db_path, P4_QUESTION, as_of=PROBE_NOW, write=False)
            baseline = first_sentence(definition["baseline"])
            graph = "nothing injected - asking the question back" if not result["injected"] else "injected"
        else:
            anchor = dict(db.execute(
                "MATCH (:Card {id:'c009'})-[:FROM]->(t:Turn) RETURN t.ts AS ts").single())
            weeks = int((parse_ts(PROBE_NOW) - parse_ts(anchor["ts"])).days // 7)
            count = NUMBER_WORDS.get(weeks, str(weeks))
            baseline = first_sentence(definition["baseline"])
            graph = f"It has been {count} weeks since the night in the northgate lot."
    finally:
        db.close()
    return definition, baseline, graph


def probe(which: str, db_path: Path = STORE):
    definition, baseline, graph = probe_result(which, db_path)
    print(f"{definition['id']}  {definition['question']}")
    if which.upper() in {"P6", "P7", "P8"}:    # before/after, not baseline/graph
        print(baseline)
        print(graph)
        return
    print(f"baseline: {baseline}")
    print(f"graph: {graph}")
    if which.upper() == "P1" and baseline == graph:
        print("MISMATCH: supersede edge is missing")


def whatif(card_id: str, db_path: Path = STORE) -> dict[str, str]:
    db = open_store(db_path, read_only=True)
    try:
        original = db.execute("MATCH (c:Card {id:$id}) RETURN c.status AS status",
                              {"id": card_id}).single()["status"]
    finally:
        db.close()
    ids = ["P1", "P2", "P3", "P4", "P5"]
    before = {p: probe_result(p, db_path)[2] for p in ids}
    flipped = "active" if original == "superseded" else "superseded"
    try:
        db = open_store(db_path)
        try:
            db.execute("MATCH (c:Card {id:$id}) SET c.status = $status",
                       {"id": card_id, "status": flipped})
        finally:
            db.close()
        after = {p: probe_result(p, db_path)[2] for p in ids}
    finally:
        db = open_store(db_path)
        try:
            db.execute("MATCH (c:Card {id:$id}) SET c.status = $status",
                       {"id": card_id, "status": original})
        finally:
            db.close()
    db = open_store(db_path, read_only=True)
    try:
        restored = db.execute("MATCH (c:Card {id:$id}) RETURN c.status AS status",
                              {"id": card_id}).single()["status"]
    finally:
        db.close()
    assert restored == original
    for p in ids:
        print(f"{p}  {before[p]} -> {after[p]}")
    return after


def why(question: str, db_path: Path = STORE) -> list[dict]:
    """One question, every candidate, one line each: score, field, verdict.

    `recall` prints the same decision as two lists; this prints it as a table
    sorted by the text score, which is where the interesting rows are — the
    high-scoring cards that were still dropped, with the reason they were.
    """
    result = recall(db_path, question, write=False)
    reasons = {r["id"]: r["reason"] for r in result["excluded"]}
    injected = {r["id"] for r in result["injected"]}
    rows = sorted(result["candidates"], key=lambda r: -r["score"])
    print(f"Q  {question}")
    print(f"{'#':>3}  {'card':<5}{'score':>7}{'rel':>7}  {'aspect':<22}verdict")
    out = []
    for n, row in enumerate(rows, start=1):
        verdict = "INJECTED" if row["id"] in injected else reasons.get(row["id"], "?")
        print(f"{n:>3}  {row['id']:<5}{row['score']:>7.2f}{row['rel']:>7.2f}  "
              f"{str(row.get('aspect') or '-'):<22}{verdict}")
        out.append({**row, "verdict": verdict})
    print(f"\n{len(injected)} injected, {len(result['excluded'])} excluded, "
          f"{len(rows)} candidates — injected + excluded == candidates: "
          f"{len(injected) + len(result['excluded']) == len(rows)}")
    if not injected:
        first = result["excluded"][0]["reason"] if result["excluded"] else "no candidates"
        print(f"nothing injected; first reason: {first}")
    return out


def meter(db_path: Path = STORE):
    series = session_series(db_path)
    print_series(series)
    print()
    # "before" is the hint the store actually assembles at the last date (the
    # timeline's own number); "after" is the same four lines collapsed into
    # the one summary that covers them.
    _, assembled = consolidation_pair(db_path, SERIES_QUESTION)
    print(f"consolidation at last date: {assembled['chars']} chars before -> "
          f"{consolidated_chars(db_path, SERIES_QUESTION)} chars after")
    return series


def token_counts(db_path: Path = STORE) -> tuple[dict, dict]:
    """Four assemblies, real tokenizer.

    A every Turn joined · B the last-20-turn window · C the assembled hint ·
    D what the prompt actually carries (B then C). C/A is the memory layer
    alone; D/A is the honest whole-prompt number.
    """
    dialogue = json.loads(DIALOGUE.read_text())
    turns = [t for s in dialogue["sessions"] for t in s["turns"]]
    as_of = turns[-1]["ts"]
    ordered = sorted(turns, key=lambda t: t["ts"])
    blocks = {
        "A": "\n".join(t["text"] for t in turns),
        "B": "\n".join(t["text"] for t in ordered[-WINDOW_TURNS:]),
        "C": recall(db_path, SERIES_QUESTION, as_of=as_of, write=False)["hint"],
    }
    blocks["D"] = blocks["B"] + blocks["C"]
    counts = {k: {e: count_tokens(text, e) for e in ENCODINGS}
              for k, text in blocks.items()}
    return blocks, counts


LABELS = {
    "A": "all turns joined",
    "B": f"last {WINDOW_TURNS}-turn window",
    "C": "assembled hint",
    "D": "prompt (B + C)",
}


def tokens(db_path: Path = STORE) -> dict:
    blocks, counts = token_counts(db_path)
    print("tokens  tiktoken, no chars/3.6 estimate")
    print(f"{'':<28}{'chars':>7}" + "".join(f"{e:>13}" for e in ENCODINGS))
    for key, label in LABELS.items():
        print(f"{key}  {label:<24}{len(blocks[key]):>7}" +
              "".join(f"{counts[key][e]:>13}" for e in ENCODINGS))
    for what, num in (("prompt vs all turns", "D"), ("memory layer only", "C")):
        saved = " / ".join(f"{1 - counts[num][e] / counts['A'][e]:.1%}" for e in ENCODINGS)
        print(f"   saved {saved}  ({what})")
    return counts


def retract(card: str, reason: str, db_path: Path = STORE) -> dict:
    """A card that was never true. No successor — supersede is the other path."""
    if not reason.strip():
        raise SystemExit("retract: a reason is required")
    db = open_store(db_path)
    try:
        row = db.execute("MATCH (c:Card {id:$id}) RETURN c.status AS status",
                         {"id": card}).single()
        if row is None:
            raise SystemExit(f"retract: no card {card}")
        before = row["status"]
        if before == "retracted":
            print(f"retract: {card}\n  already retracted, nothing written")
            return {"status": before, "wrote": False}
        db.autocommit = False
        db.execute("MATCH (c:Card {id:$id}) SET c.status = 'retracted'", {"id": card})
        n = db.execute("MATCH (q:Query) RETURN count(q) AS n").single()["n"]
        qid = f"q{n + 1:03d}"
        db.execute(
            "CREATE (:Query {id:$id, ts:$ts, raw:$raw, keywords:$keywords, "
            "budget_chars:0})",
            {"id": qid, "ts": as_utc_iso(None), "raw": f"retract {card}",
             "keywords": ["retract", card]},
        )
        db.execute(
            "MATCH (q:Query {id:$qid}), (c:Card {id:$cid}) "
            "CREATE (q)-[:EXCLUDED {reason:$reason}]->(c)",
            {"qid": qid, "cid": card, "reason": "retracted"},
        )
        db.commit()
        db.autocommit = True
        print(f"retract: {card}\n  {before} -> retracted\n  reason: {reason}")
        return {"status": "retracted", "before": before, "wrote": True}
    finally:
        db.close()


MONTHS = (r"(?:january|february|march|april|may|june|july|august|september|"
          r"october|november|december)")
# A value the sentence actually states. "the interview went badly" names the
# field and gives no value; a card that claims a field without a value pushes
# the card that has one out of the store, which is worse than claiming nothing.
WHEN = rf"(?:\b\d{{1,2}}(?:st|nd|rd|th)?\b|{MONTHS}|next month|next week|tonight)"
# The subject of the sentence, for fields that are about the user's own life.
PET_SUBJECT = r"(?:pepper|dog|poodle|pup|pet|animal)"
# A sentence about someone else is not a statement about the user's home, job or
# pet. Without this, "my cousin is moving to berlin" took home.move_date and
# superseded the user's own move.
THIRD_PARTY = (r"\bmy (?:cousin|brother|sister|friend|mum|mom|dad|mother|father|"
               r"partner|colleague|boss|neighbou?r|uncle|aunt)\b")

STATEMENT_RULES = [
    # Ordered: the narrow reading comes first, so "interview moved again" is a
    # rescheduled interview and not a change of address.
    (r"\b(?:\d{1,2})\s*(?:years? old|yrs? old|yo)\b|\bturned\s+\d{1,2}\b", "pet.age"),
    (r"\b\d+(?:\.\d+)?\s*(?:kg|kilos?|kgs?|lbs?|pounds?)\b", "pet.weight"),
    (rf"\b{PET_SUBJECT}\b.*\b(?:feed|feeds|fed|feeding|food|meal)\b"
     rf"|\b(?:feed|feeds|fed|feeding)\b.*\b{PET_SUBJECT}\b", "pet.feeding"),
    (rf"\b{PET_SUBJECT}\b.*\b(?:walking|walk|health|hip|stomach|sick|better|"
     rf"eating|eats|ok|okay)\b", "pet.health"),
    (rf"\b{PET_SUBJECT}\b.*\b(?:name|called|breed)\b", "pet.name"),
    (r"\b(?:vet|clinic)\b", "pet.vet.place"),
    (r"\brent\b|\brent'?s\b|\bdeposit\b", "home.rent"),
    (rf"\b(?:interview|halcyon)\b.*{WHEN}|\b{WHEN}\b.*\b(?:interview|halcyon)\b",
     "job.interview.date"),
    (rf"\b(?:moving|move|moved)\b.*{WHEN}|\b{WHEN}\b.*\b(?:moving|move|moved)\b",
     "home.move_date"),
    (r"\b(?:milk tea|coffee|jasmine|oolong|matcha)\b", "drink.current"),
    (r"\b(?:shop|cafe|awning)\b", "shop.tea"),
]


def statement_aspect(text: str) -> str | None:
    """Best-effort aspect for a new card. An unrecognised statement still
    becomes a card; it just does not join the closed world.

    The patterns below reach eleven of the twenty-four declared fields. The
    other thirteen arrive only through an explicit `aspect=` argument, which is
    how the seed writes them. So `remember("my flat is on the fifth floor")`
    adds a card that no aspect owns, and a later "which floor" is a Gap — the
    statement is in the store, the field was never claimed. Widening this table
    is the honest way to widen the declaration; guessing an aspect from a loose
    pattern is not, because a wrong aspect makes `aspect_mismatch` drop the
    right card.
    """
    for pattern, aspect in STATEMENT_RULES:
        if re.search(pattern, (text or "").lower()):
            if re.search(THIRD_PARTY, (text or "").lower()) and not aspect.startswith("sister."):
                return None
            return aspect
    return None


# A capitalised word is not a name: these are the ones that turn up mid-sentence
# without introducing anything. Anything else that is capitalised and not at the
# start of a sentence is treated as a name the store has not seen.
_NOT_NAMES = {
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "i", "i'm", "i've", "i'll",
    "ok", "okay", "north", "south", "east", "west",
}


# Words that start a sentence without being a name. A first word that is not
# one of these and is capitalised is taken as a name: "Marco lives in Lisbon"
# is a memory about Marco, and skipping the first word lost him.
_SENTENCE_STARTERS = {
    "the", "a", "an", "my", "his", "her", "our", "their", "your", "this", "that",
    "these", "those", "there", "here", "it", "he", "she", "we", "they", "you",
    "what", "when", "where", "which", "who", "how", "why", "if", "and", "but",
    "so", "then", "please", "thanks", "today", "yesterday", "tomorrow", "later",
    "also", "still", "just", "maybe", "yes", "no", "not", "one", "two", "some",
    # Quantifiers and connectives open sentences as often as "the" does, and
    # none of them is a name: "Another interview at Acme" introduced "another".
    "another", "other", "others", "both", "each", "every", "either", "neither",
    "all", "any", "many", "most", "much", "more", "less", "few", "several",
    "first", "second", "third", "last", "next", "same", "only", "own", "such",
    "even", "never", "always", "often", "usually", "sometimes", "again", "once",
    "actually", "really", "probably", "definitely", "anyway", "however",
    "instead", "meanwhile", "afterwards", "finally", "firstly", "secondly",
}


def introduced_names(text: str, known: set[str]) -> list[str]:
    """Capitalised names the store does not have yet.

    A sentence's first word is capitalised for grammar, so it is only taken as
    a name when it is not a word that starts sentences. Everything else is taken
    at face value and marked `kind:'named'` — the store does not know whether
    Marco is a person or a city, and saying `person` would be a guess dressed as
    data.
    """
    out = []
    for match in re.finditer(r"\b[A-Z][a-z]{2,}\b", text or ""):
        name = match.group(0).lower()
        if name in _NOT_NAMES or name in STOPWORDS or name in known or name in out:
            continue
        before = (text[:match.start()] or "").rstrip()
        if (not before or before[-1] in ".!?\n") and name in _SENTENCE_STARTERS:
            continue                              # first word, and not a name
        out.append(name)
    return out


def next_id(db, label: str, prefix: str) -> str:
    rows = [r["id"] for r in db.execute(f"MATCH (n:{label}) RETURN n.id AS id")]
    nums = [int(m.group(1)) for r in rows
            if (m := re.fullmatch(prefix + r"(\d+)", r or ""))]
    return f"{prefix}{max(nums, default=0) + 1:03d}"


def remember(text: str, db_path: Path = STORE, *, speaker: str = "user",
             ts: str | None = None, entity: str | None = None,
             aspect: str | None = None, corrects: str | None = None,
             supersede_same_aspect: bool = True) -> dict:
    """One turn in, one card and its edges out.

    This is the write path the demo was missing: a Turn, a Card, `FROM`,
    `MENTIONS`, and — when the new card states a field the store already
    holds — a `SUPERSEDED_BY` with a `since`, so a replay of an earlier date
    still sees the old value.
    """
    if not text.strip():
        raise SystemExit("remember: empty text")
    when = as_utc_iso(ts)
    db = open_store(db_path)
    try:
        db.autocommit = False
        tid = next_id(db, "Turn", "t")
        db.execute("CREATE (:Turn {id:$id, role:$role, ts:$ts, text:$text})",
                   {"id": tid, "role": speaker, "ts": when, "text": text})
        cid = next_id(db, "Card", "c")

        # entities: names already in the store, an explicit --entity, and a
        # capitalised name the sentence introduces. Without the third, a memory
        # about a new person or a new city joined the graph with no MENTIONS
        # edge, and nothing could ever reach it through the entity path again.
        # Computed before the card so the aspect can be checked against them.
        names = {r["name"] for r in db.execute("MATCH (e:Entity) RETURN e.name AS name")}
        mentioned = sorted(n for n in names if re.search(rf"\b{re.escape(n)}\b",
                                                         text.lower()))
        if entity and entity.lower() not in mentioned:
            mentioned.append(entity.lower())
        for name in introduced_names(text, names):
            if name not in mentioned:
                mentioned.append(name)

        slot = aspect or statement_aspect(text)
        if slot and not aspect:
            # A guess joins the closed world only when the sentence is about the
            # same thing the field already holds. "i turned 30 last week" is
            # pet.age by pattern and would replace the dog's age; "the shop was
            # closed today" would replace which shop makes the tea. Same field,
            # different subject — the pattern cannot see the difference, the
            # MENTIONS edge can. With no existing card there is nothing to
            # disagree with, so a genuinely new field still gets written.
            holders = aspect_holders(db, slot, when)
            if holders:
                held = {r["name"] for r in db.execute(
                    "MATCH (c:Card)-[:MENTIONS]->(e:Entity) WHERE c.id IN $ids "
                    "RETURN DISTINCT e.name AS name", {"ids": holders})}
                if not (set(mentioned) & held):
                    slot = None

        db.execute(
            "CREATE (:Card {id:$id, text:$text, first_sentence:$first, status:'active', "
            "kind:'fact', ts:$ts, access:0, vec:$vec, aspect:$aspect})",
            {"id": cid, "text": text, "first": first_sentence(text), "ts": when,
             "vec": hashvec(text), "aspect": slot})
        db.execute("MATCH (c:Card {id:$cid}), (t:Turn {id:$tid}) CREATE (c)-[:FROM]->(t)",
                   {"cid": cid, "tid": tid})

        for name in mentioned:
            # .single() raises on zero rows, so a name the store has never seen
            # could not be written at all — the first `remember` about a new
            # person died here instead of creating the Entity.
            found = list(db.execute("MATCH (e:Entity {name:$name}) RETURN e.id AS id",
                                    {"name": name}))
            if found:
                eid = found[0]["id"]
            else:
                eid = f"e_{re.sub(r'[^a-z0-9]+', '_', name)}"
                kind = "person" if name == (entity or "").lower() else "named"
                db.execute("CREATE (:Entity {id:$id, name:$name, kind:$kind})",
                           {"id": eid, "name": name, "kind": kind})
            db.execute("MATCH (c:Card {id:$cid}), (e:Entity {id:$eid}) "
                       "CREATE (c)-[:MENTIONS]->(e)", {"cid": cid, "eid": eid})

        replaced = None
        if corrects:
            replaced = corrects
        elif supersede_same_aspect and slot:
            holders = [h for h in aspect_holders(db, slot, when) if h != cid]
            if len(holders) == 1:
                replaced = holders[0]
        if replaced:
            db.execute("MATCH (a:Card {id:$old}), (b:Card {id:$new}) "
                       "MERGE (a)-[r:SUPERSEDED_BY]->(b) SET r.since = $since",
                       {"old": replaced, "new": cid, "since": when})
            db.execute("MATCH (a:Card {id:$old}) SET a.status = 'superseded'",
                       {"old": replaced})
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
    out = {"card": cid, "turn": tid, "ts": when, "aspect": slot,
           "entities": mentioned, "supersedes": replaced}
    print(f"remember: {cid} <- {tid}")
    print(f"  text:    {text}")
    if slot:
        print(f"  aspect:  {slot}")
    if mentioned:
        print(f"  mentions: {', '.join(mentioned)}")
    if replaced:
        print(f"  supersedes: {replaced} (same aspect, since {when})")
    return out


def gaps(db_path: Path = STORE) -> list[dict]:
    """Questions that reached no card at all. Read-only."""
    db = open_store(db_path, read_only=True)
    try:
        return [dict(r) for r in db.execute(
            "MATCH (g:Gap) RETURN g.id AS id, g.question AS question, "
            "g.ts AS ts, g.reason AS reason ORDER BY g.ts, g.id")]
    finally:
        db.close()


def supersede(old: str, new: str, db_path: Path = STORE, *, since: str | None = None) -> dict:
    """Write the edge at runtime, not in the seed. Idempotent.

    `since` defaults to now; a replay before it still sees the old card, so a
    correction does not rewrite the past."""
    if old == new:
        raise SystemExit("supersede: old and new are the same card")
    db = open_store(db_path)
    try:
        found = {r["id"] for r in db.execute(
            "MATCH (c:Card) WHERE c.id IN $ids RETURN c.id AS id", {"ids": [old, new]})}
        missing = sorted({old, new} - found)
        if missing:
            raise SystemExit(f"supersede: no card {', '.join(missing)}")
        before = db.execute("MATCH (a:Card {id:$old}) RETURN a.status AS status",
                            {"old": old}).single()["status"]
        edge = db.execute(
            "MATCH (:Card {id:$old})-[:SUPERSEDED_BY]->(:Card {id:$new}) "
            "RETURN count(*) AS n", {"old": old, "new": new}).single()["n"]
        if edge and before == "superseded":
            print(f"supersede: {old} -> {new}\n  already recorded, nothing written")
            return {"edge": edge, "status": before, "wrote": False}
        succ = db.execute("MATCH (:Card {id:$old})-[:SUPERSEDED_BY]->() "
                          "RETURN count(*) AS n", {"old": old}).single()["n"]
        if succ:
            raise SystemExit(f"supersede: {old} already has a successor; retract it instead")
        seen, cur = set(), new
        while cur and cur not in seen:
            seen.add(cur)
            nxt = None
            for r in db.execute("MATCH (:Card {id:$id})-[:SUPERSEDED_BY]->(b:Card) "
                                "RETURN b.id AS b", {"id": cur}):
                nxt = r["b"]
            cur = nxt
        if old in seen:
            raise SystemExit(f"supersede: {old} -> {new} would close a cycle")
        db.autocommit = False
        db.execute("MATCH (a:Card {id:$old}), (b:Card {id:$new}) "
                   "MERGE (a)-[r:SUPERSEDED_BY]->(b) SET r.since = $since",
                   {"old": old, "new": new, "since": as_utc_iso(since)})
        db.execute("MATCH (a:Card {id:$old}) SET a.status = 'superseded'", {"old": old})
        n = db.execute("MATCH (q:Query) RETURN count(q) AS n").single()["n"]
        qid = f"q{n + 1:03d}"
        db.execute(
            "CREATE (:Query {id:$id, ts:$ts, raw:$raw, keywords:$keywords, "
            "budget_chars:0})",
            {"id": qid, "ts": as_utc_iso(None), "raw": f"supersede {old} {new}",
             "keywords": ["supersede", old, new]},
        )
        db.commit()
    finally:
        db.close()
    check = open_store(db_path, read_only=True)
    try:
        after = check.execute("MATCH (a:Card {id:$old}) RETURN a.status AS status",
                              {"old": old}).single()["status"]
        edges = check.execute(
            "MATCH (:Card {id:$old})-[:SUPERSEDED_BY]->(:Card {id:$new}) "
            "RETURN count(*) AS n", {"old": old, "new": new}).single()["n"]
    finally:
        check.close()
    assert after == "superseded" and edges == 1, (after, edges)
    print(f"supersede: {old} -> {new}")
    print(f"  status: {before} -> {after}")
    print(f"  edge:   {edges} SUPERSEDED_BY, query {qid}")
    return {"edge": edges, "status": after, "wrote": True, "query": qid}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("seed")
    recall_cmd = sub.add_parser("recall")
    recall_cmd.add_argument("question", nargs="+")
    recall_cmd.add_argument("--as-of")
    recall_cmd.add_argument("--no-window", action="store_true",
                            help="do not hide cards whose turn is in the 20-turn window")
    recall_cmd.add_argument("--pull", metavar="CARD_ID",
                            help="the card whose detail was actually opened")
    ask_cmd = sub.add_parser("ask")
    ask_cmd.add_argument("question", nargs="+")
    ask_cmd.add_argument("--as-of")
    ask_cmd.add_argument("--no-window", action="store_true")
    ask_cmd.add_argument("--record", action="store_true",
                         help="also write the INJECTED / EXCLUDED edges")
    ask_cmd.add_argument("--json", action="store_true")
    sub.add_parser("ledger")
    audit_cmd = sub.add_parser("audit")
    audit_cmd.add_argument("card_id")
    sub.add_parser("meter")
    why_cmd = sub.add_parser("why")
    why_cmd.add_argument("question", nargs="+")
    sub.add_parser("tokens")
    supersede_cmd = sub.add_parser("supersede")
    supersede_cmd.add_argument("old")
    supersede_cmd.add_argument("new")
    supersede_cmd.add_argument("--since", help="when the successor took over (default: now)")
    remember_cmd = sub.add_parser("remember")
    remember_cmd.add_argument("text", nargs="+", help="the turn to record")
    remember_cmd.add_argument("--speaker", default="user")
    remember_cmd.add_argument("--ts", help="when it was said (default: now)")
    remember_cmd.add_argument("--entity", help="name to link, created if missing")
    remember_cmd.add_argument("--aspect", help="which declared field it states")
    remember_cmd.add_argument("--corrects", metavar="CARD_ID",
                              help="the card this one replaces")
    remember_cmd.add_argument("--no-supersede", action="store_true",
                              help="record it without retiring the older card")
    retract_cmd = sub.add_parser("retract")
    retract_cmd.add_argument("card_id")
    retract_cmd.add_argument("reason", nargs="+",
                             help="why it was never true (required)")
    sub.add_parser("gaps")
    probe_cmd = sub.add_parser("probe")
    probe_cmd.add_argument("probe_id")
    whatif_cmd = sub.add_parser("whatif")
    whatif_cmd.add_argument("card_id")
    for cmd in sub.choices.values():
        cmd.add_argument("--store", help=f"store path (default: {STORE})")
    args = parser.parse_args()
    db = Path(args.store) if args.store is not None else STORE
    if args.command != "seed" and not (db.is_file() and db.stat().st_size > 0):
        raise SystemExit(f"no store at {db} — copy one first: cp store/memory.rl {db}")

    if args.command == "seed":
        if args.store is not None:  # seed/load.py owns its fixed output path
            raise SystemExit("seed writes store/memory.rl only; --store is not supported")
        runpy.run_path(str(ROOT / "seed" / "load.py"), run_name="__main__")
    elif args.command == "recall":
        print_recall(recall(db, " ".join(args.question), as_of=args.as_of,
                            pull=args.pull, hide_recent=not args.no_window))
    elif args.command == "ask":
        result = recall(db, " ".join(args.question), as_of=args.as_of,
                        write=args.record, hide_recent=not args.no_window)
        if args.json:
            print(json.dumps(ask_payload(db, result, as_of=args.as_of,
                                         recorded=args.record), ensure_ascii=False))
        else:
            print_ask(result)
    elif args.command == "ledger":
        ledger(db)
    elif args.command == "audit":
        audit(args.card_id, db)
    elif args.command == "meter":
        meter(db)
    elif args.command == "why":
        why(" ".join(args.question), db)
    elif args.command == "tokens":
        tokens(db)
    elif args.command == "supersede":
        supersede(args.old, args.new, db, since=args.since)
    elif args.command == "remember":
        remember(" ".join(args.text), db, speaker=args.speaker, ts=args.ts,
                 entity=args.entity, aspect=args.aspect, corrects=args.corrects,
                 supersede_same_aspect=not args.no_supersede)
    elif args.command == "retract":
        retract(args.card_id, " ".join(args.reason), db)
    elif args.command == "gaps":
        found = gaps(db)
        if not found:
            print("gaps: none — every question so far reached at least one card")
        else:
            print(f"gaps ({len(found)}):")
            for g in found:
                print(f"  {g['id']}  {g['ts'][:10]}  {g['question']}")
                print(f"        {g['reason']}")
    elif args.command == "probe":
        probe(args.probe_id, db)
    elif args.command == "whatif":
        whatif(args.card_id, db)


if __name__ == "__main__":
    main()
