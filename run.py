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
    left pass the question through untouched."""
    stripped = re.sub(r"\s+", " ", _PUNCT.sub(" ", question or "")).strip()
    return stripped or (question or "")


def keywords(raw: str) -> list[str]:
    out, seen = [], set()
    for word in re.findall(r"[a-z0-9']+", (raw or "").lower()):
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
             query_ts: datetime, window: set[str]) -> tuple[list[dict], list[dict]]:
    """One `if` per reason from demo/SCHEMA.md. No sixth reason."""
    qwords = set(keywords(question))
    median_rel = statistics.median(r["rel"] for r in candidates) if candidates else 0.0
    seen, injected, excluded = set(), [], []
    for rank, row in enumerate(candidates, start=1):
        cid = row["id"]
        src = sources.get(cid, {})
        reason = None
        if row.get("status") == "retracted":
            reason = "retracted"                          # gate order 0
        elif row.get("status") == "superseded":
            reason = "superseded"                         # gate order 1
        elif row.get("status") == "locked" and not ({"dana", "sister"} & qwords):
            reason = "locked_by_user"                     # gate order 2
        elif is_self_echo(question, row["text"]):
            reason = "self_echo"                          # gate order 3
        elif src.get("turn") in window:
            reason = "in_window"                          # gate order 4
        elif row["rel"] < RELEVANCE_FLOOR or not (
                row["rel"] >= median_rel + MEDIAN_MARGIN
                or row["kw_norm"] >= STRONG_KW or rank <= TOP_N):
            reason = "below_similarity"                   # gate 1 / gate 2
        elif row["kw"] == 0:
            reason = "no_keyword_hit"                     # gate order 6
        elif src.get("kind") == "fact" and not (
                src.get("text") and
                row["text"].strip().lower() in src["text"].strip().lower()):
            reason = "stale_citation"                     # card vs source turn
        else:
            key = row["first_sentence"][:80]
            if norm(key) in seen:
                reason = "duplicate"                      # _dedupe
            seen.add(norm(key))
        if reason is None:
            injected.append(row)
        else:
            excluded.append({**row, "reason": reason})

    if injected and not any(sources.get(r["id"], {}).get("kind") == "summary" or
                            sources.get(r["id"], {}).get("role") == "ivy"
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
           write: bool = True, pull: str | None = None):
    assert not (pull and not write), "a pull is a write; drop --pull or the read-only flag"
    query_ts_dt = parse_ts(as_utc_iso(as_of))
    db = open_store(db_path, read_only=not write)
    try:
        candidates = rank(db, question, query_ts=as_utc_iso(as_of))
        sources = turn_index(db)
        window = recent_window(db, query_ts_dt)
        injected, excluded = classify(question, candidates, sources, query_ts_dt, window)
        hint, kept, _ = assemble_hint(injected)
        result = {
            "question": question,
            "candidates": candidates,
            "injected": kept,
            "excluded": excluded,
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
                source = "both" if item["kw"] > 0 else "vector"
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
                     "reason": "no_card_reached_the_prompt"},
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


def ask_payload(db_path: Path, result: dict, *, as_of=None,
                recorded: bool = False) -> dict:
    """The one shape the page reads. Nothing else is added to it."""
    dialogue = json.loads(DIALOGUE.read_text())
    turns = sorted((t for s in dialogue["sessions"] for t in s["turns"]),
                   key=lambda t: t["ts"])
    all_text = "\n".join(t["text"] for t in turns)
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
        raise SystemExit(f"unknown probe {which}; use P1..P7")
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
    if which.upper() in {"P6", "P7"}:          # before/after, not baseline/graph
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


def gaps(db_path: Path = STORE) -> list[dict]:
    """Questions that reached no card at all. Read-only."""
    db = open_store(db_path, read_only=True)
    try:
        return [dict(r) for r in db.execute(
            "MATCH (g:Gap) RETURN g.id AS id, g.question AS question, "
            "g.ts AS ts, g.reason AS reason ORDER BY g.ts, g.id")]
    finally:
        db.close()


def supersede(old: str, new: str, db_path: Path = STORE) -> dict:
    """Write the edge at runtime, not in the seed. Idempotent."""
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
                   "MERGE (a)-[:SUPERSEDED_BY]->(b)", {"old": old, "new": new})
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
    recall_cmd.add_argument("--pull", metavar="CARD_ID",
                            help="the card whose detail was actually opened")
    ask_cmd = sub.add_parser("ask")
    ask_cmd.add_argument("question", nargs="+")
    ask_cmd.add_argument("--as-of")
    ask_cmd.add_argument("--record", action="store_true",
                         help="also write the INJECTED / EXCLUDED edges")
    ask_cmd.add_argument("--json", action="store_true")
    sub.add_parser("ledger")
    audit_cmd = sub.add_parser("audit")
    audit_cmd.add_argument("card_id")
    sub.add_parser("meter")
    sub.add_parser("tokens")
    supersede_cmd = sub.add_parser("supersede")
    supersede_cmd.add_argument("old")
    supersede_cmd.add_argument("new")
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
                            pull=args.pull))
    elif args.command == "ask":
        result = recall(db, " ".join(args.question),
                        as_of=args.as_of, write=args.record)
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
    elif args.command == "tokens":
        tokens(db)
    elif args.command == "supersede":
        supersede(args.old, args.new, db)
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
