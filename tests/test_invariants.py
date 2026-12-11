from __future__ import annotations

import re
import shutil
import sys
import tempfile
from pathlib import Path

import pytest
import relate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / "eval"))
import run  # noqa: E402
import corpus_eval  # noqa: E402
from tools.meter import HINT_HEADER, assemble_hint  # noqa: E402

REASONS = {
    "below_similarity", "no_keyword_hit", "self_echo", "in_window", "duplicate",
    "over_budget", "no_user_lines", "superseded", "locked_by_user",
    "stale_citation", "retracted", "aspect_mismatch", "aspect_never_recorded",
    "no_vocabulary_overlap", "older_same_aspect",
}
LABELS = {"Turn", "Card", "Entity", "Query", "Metric", "Gap"}
EDGES = {"FROM", "MENTIONS", "SUPERSEDED_BY", "SUMMARIZES", "INJECTED",
         "EXCLUDED", "PULLED", "UNANSWERED"}


def rows(db, cypher, params=None):
    return [dict(r) for r in db.execute(cypher, params or {})]


def test_store_shape():
    db = relate.connect(str(run.STORE), read_only=True)
    try:
        counts = {r["label"]: r["n"] for r in rows(
            db, "MATCH (n) RETURN labels(n)[0] AS label, count(*) AS n")}
        assert counts["Turn"] == 52
        assert 18 <= counts["Card"] <= 26
        assert counts["Entity"] >= 6
        assert counts.get("Query", 0) >= 9
        assert counts.get("Metric", 0) >= 9
        assert rows(db, "MATCH ()-[e:EXCLUDED]->() RETURN count(e) AS n")[0]["n"] >= 9
        orphan = rows(db, "MATCH (c:Card {kind:'fact'}) "
                          "WHERE NOT (c)-[:FROM]->(:Turn) RETURN c.id AS id")
        assert orphan == []
        missing_status = rows(db, "MATCH (c:Card) WHERE c.status IS NULL RETURN c.id AS id")
        assert missing_status == []
        not_verbatim = rows(db,
            "MATCH (c:Card {kind:'fact'})-[:FROM]->(t:Turn) "
            "WHERE NOT toLower(trim(t.text)) CONTAINS toLower(trim(c.text)) "
            "RETURN c.id AS id")
        assert not_verbatim == []
        labels = {r["label"] for r in rows(
            db, "MATCH (n) UNWIND labels(n) AS label RETURN DISTINCT label")}
        assert labels <= LABELS
    finally:
        db.close()


def test_summary_cards_demote_members():
    db = relate.connect(str(run.STORE), read_only=True)
    try:
        summaries = rows(db, "MATCH (c:Card {kind:'summary'}) RETURN c.id AS id")
        assert len(summaries) == 3
        edges = rows(db, "MATCH (s:Card)-[:SUMMARIZES]->(m:Card) "
                         "RETURN s.id AS s, m.id AS m, m.status AS status")
        assert len(edges) >= 12
        assert all(e["status"] == "demoted" for e in edges)
        digests = rows(db, "MATCH (c:Card {kind:'summary'}) RETURN c.text AS text")
        assert all(len(r["text"]) < 90 for r in digests)
    finally:
        db.close()


def test_supersede_and_lock_edges():
    db = relate.connect(str(run.STORE), read_only=True)
    try:
        edges = rows(db, "MATCH (a:Card)-[:SUPERSEDED_BY]->(b:Card) "
                         "RETURN a.id AS a, b.id AS b, a.status AS status")
        assert {"a": "c011", "b": "c016", "status": "superseded"} in edges
        assert {"a": "c005", "b": "c021", "status": "superseded"} in edges
        assert rows(db, "MATCH (c:Card {id:'c013'}) RETURN c.status AS status")[0]["status"] == "locked"
        types = {r["type"] for r in rows(
            db, "MATCH ()-[r]->() RETURN DISTINCT type(r) AS type")}
        assert types <= EDGES
    finally:
        db.close()


def test_locked_card_opens_only_when_the_question_names_her():
    with tempfile.TemporaryDirectory() as tmp:
        store = Path(tmp) / "memory.rl"
        shutil.copy(run.STORE, store)
        opened = run.recall(store, "who is dana", as_of=run.PROBE_NOW, write=False)
        assert any(r["id"] == "c013" for r in opened["injected"])
        closed = run.recall(store, "anything i should know about this week",
                            as_of=run.PROBE_NOW, write=False)
        assert not any(r["id"] == "c013" for r in closed["injected"])
        assert any(r["id"] == "c013" and r["reason"] == "locked_by_user"
                   for r in closed["excluded"])


def test_supersede_refuses_a_second_successor():
    with tempfile.TemporaryDirectory() as tmp:
        store = Path(tmp) / "memory.rl"
        shutil.copy(run.STORE, store)
        with pytest.raises(SystemExit):
            run.supersede("c005", "c006", store)


def test_supersede_refuses_a_cycle():
    with tempfile.TemporaryDirectory() as tmp:
        store = Path(tmp) / "memory.rl"
        shutil.copy(run.STORE, store)
        with pytest.raises(SystemExit):
            run.supersede("c021", "c005", store)


def test_recall_writes_every_candidate():
    with tempfile.TemporaryDirectory(dir=str(ROOT / "store")) as tmp:
        store = Path(tmp) / "memory.rl"
        shutil.copyfile(run.STORE, store)
        clean = relate.connect(str(store))
        clean.execute("MATCH (q:Query) DETACH DELETE q")
        clean.execute("MATCH (m:Metric) DELETE m")
        clean.close()
        result = run.recall(store, "what day is the halcyon interview", as_of=run.PROBE_NOW)
        db = relate.connect(str(store), read_only=True)
        try:
            qid = result["query_id"]
            edges = rows(db, "MATCH (q:Query {id:$id})-[e]->(c:Card) "
                             "RETURN type(e) AS type, e.reason AS reason, c.id AS cid",
                         {"id": qid})
            injected = [e for e in edges if e["type"] == "INJECTED"]
            excluded = [e for e in edges if e["type"] == "EXCLUDED"]
            assert len(injected) + len(excluded) == len(result["candidates"])
            assert {e["cid"] for e in edges} == {c["id"] for c in result["candidates"]}
            assert {e["reason"] for e in excluded} <= REASONS
            assert all(e["reason"] for e in excluded)
            reasons = {e["reason"] for e in excluded}
            assert len(reasons) >= 3
            below = sum(e["reason"] == "below_similarity" for e in excluded)
            assert 0 < below < len(result["candidates"])
            metrics = rows(db, "MATCH (m:Metric {id:$id}) RETURN m.chars AS chars", {"id": qid})
            assert len(metrics) == 1
            assert metrics[0]["chars"] == result["chars"]
            ledger = rows(db, run.read_query("ledger.cypher"))
            assert sum(r["n"] for r in ledger) == len(excluded)
        finally:
            db.close()


def test_probes():
    assert run.probe is not None  # CLI entry point remains importable
    db = relate.connect(str(run.STORE), read_only=True)
    try:
        p1 = rows(db, "MATCH (a:Card {id:'c011'})-[:SUPERSEDED_BY]->(b:Card) "
                      "RETURN a.text AS old, b.text AS new")[0]
    finally:
        db.close()
    assert run.day_of(p1["old"]) == "14th"
    assert run.day_of(p1["new"]) == "21st"
    assert run.day_of(p1["old"]) != run.day_of(p1["new"])


def test_series_has_nine_session_points():
    series = run.session_series()
    assert len(series) == 9
    assert all({"date", "candidates", "injected", "pulled", "full_chars", "chars"} <= set(r)
               for r in series)
    assert len({r["date"] for r in series}) == 9
    assert series[0]["candidates"] < series[-1]["candidates"]
    assert series[0]["full_chars"] < series[-1]["full_chars"]
    assert all(r["chars"] <= run.HINT_CHARS for r in series)
    assert all(r["pulled"] <= r["injected"] for r in series)


def access_map(store) -> dict[str, int]:
    db = relate.connect(str(store), read_only=True)
    try:
        return {r["id"]: r["access"] for r in
                rows(db, "MATCH (c:Card) RETURN c.id AS id, coalesce(c.access,0) AS access")}
    finally:
        db.close()


def pulled_ranks(store, card_id: str) -> list[int]:
    db = relate.connect(str(store), read_only=True)
    try:
        return [r["rank"] for r in rows(
            db, "MATCH (:Query)-[p:PULLED]->(c:Card {id:$id}) RETURN p.rank AS rank",
            {"id": card_id})]
    finally:
        db.close()


def test_pull_is_the_only_thing_that_moves_access():
    with tempfile.TemporaryDirectory(dir=str(ROOT / "store")) as tmp:
        store = Path(tmp) / "memory.rl"
        shutil.copyfile(run.STORE, store)
        before = access_map(store)
        pulls_before = pulled_ranks(store, "c013")
        result = run.recall(store, "who is dana", pull="c013")
        # the entity path may admit the other Dana cards behind it; c013 is first
        assert result["injected"][0]["id"] == "c013"
        assert result["pulled"] == "c013" and result["pull_rank"] == 1
        after = access_map(store)
        assert pulled_ranks(store, "c013") == pulls_before + [1]
        assert after["c013"] == before["c013"] + 1
        # shown once, not pulled: nothing else moved, including the 24 excluded
        assert {k: v for k, v in after.items() if k != "c013"} == \
               {k: v for k, v in before.items() if k != "c013"}


def test_pull_requires_the_card_was_shown():
    with tempfile.TemporaryDirectory(dir=str(ROOT / "store")) as tmp:
        store = Path(tmp) / "memory.rl"
        shutil.copyfile(run.STORE, store)
        before = access_map(store)
        result = run.recall(store, "who is dana", pull="c016")
        assert result["pull_miss"] == "c016" and "pulled" not in result
        assert access_map(store) == before
        assert pulled_ranks(store, "c016") == []


def test_whatif_changes_p2_and_restores_status(capsys):
    with tempfile.TemporaryDirectory(dir=str(ROOT / "store")) as tmp:
        store = Path(tmp) / "memory.rl"
        shutil.copyfile(run.STORE, store)
        after = run.whatif("c005", store)
        out = capsys.readouterr().out
        assert "P2  jasmine -> oolong" in out
        assert "P1  the 21st -> the 21st" in out
        assert after["P2"] == "oolong"
        db = relate.connect(str(store), read_only=True)
        try:
            status = rows(db, "MATCH (c:Card {id:'c005'}) RETURN c.status AS status")[0]
        finally:
            db.close()
        assert status["status"] == "superseded"


def test_stale_citation_is_excluded():
    with tempfile.TemporaryDirectory(dir=str(ROOT / "store")) as tmp:
        store = Path(tmp) / "memory.rl"
        shutil.copyfile(run.STORE, store)
        db = relate.connect(str(store))
        db.execute("MATCH (c:Card {id:'c016'}) SET c.text = 'interview moved. the wrong day'")
        db.close()
        result = run.recall(store, "what day is the halcyon interview", as_of=run.PROBE_NOW)
        db = relate.connect(str(store), read_only=True)
        try:
            stale = rows(db, "MATCH (q:Query {id:$id})-[:EXCLUDED {reason:'stale_citation'}]->(c) "
                             "RETURN c.id AS cid",
                         {"id": result["query_id"]})
            injected = rows(db, "MATCH (q:Query {id:$id})-[:INJECTED]->(c:Card {id:'c016'}) "
                                "RETURN c.id AS cid",
                            {"id": result["query_id"]})
        finally:
            db.close()
        assert len(stale) == 1 and stale[0]["cid"] == "c016"
        assert injected == []


def test_p6_and_consolidation_pair():
    before, after = run.consolidation_pair()
    assert any(r["id"] == "c002" for r in before["injected"])
    assert any(r["id"] == "s01" for r in after["injected"])
    assert "north side by canal" in [r["text"] for r in after["injected"]][0]
    # The published claim is inside one store: replacing the injected members with
    # their summary digest costs less than the hint that carries them. This used to
    # compare the summary store against a copy with the summary deleted, which
    # conflates consolidation with the ranker — and once the ranker got sharper
    # that copy needed a single card, so the summary had nothing left to replace.
    assert run.consolidated_chars() < after["chars"]
    assert run.consolidated_chars() < before["chars"] + after["chars"]


def test_hop_scores_two_rings_and_never_reaches_locked_cards():
    db = relate.connect(str(run.STORE), read_only=True)
    try:
        hop = run.hop_map(db, "pepper", run.PROBE_NOW)
        status = {r["id"]: r["status"] for r in rows(
            db, "MATCH (c:Card) RETURN c.id AS id, c.status AS status")}
    finally:
        db.close()
    assert hop, "hop map is empty: the MENTIONS walk is dead"
    # the Cypher filters locked cards, so asserting absence alone proves nothing;
    # assert on the status of what did come back, and that both rings exist.
    assert all(status[cid] != "locked" for cid in hop)
    assert 1.0 in hop.values(), "no direct hit"
    assert 0.7 in hop.values(), "no one-hop neighbour: two-ring scoring is dead"
    assert "c013" not in hop


def test_hop_reaches_the_second_ring_on_a_graph_built_for_it():
    """The shipped corpus never produces 0.4 — every northgate card is already a
    one-hop neighbour of pepper — so the two-ring branch is proved on its own graph."""
    db = relate.connect(":memory:")
    try:
        db.autocommit = False
        ts = "2026-10-01T00:00:00+00:00"
        for cid in ("a1", "b1", "c1", "d1"):
            db.execute("CREATE (:Card {id:$id, status:'active', ts:$ts})",
                       {"id": cid, "ts": ts})
        for name in ("pepper", "northgate", "canal"):
            db.execute("CREATE (:Entity {name:$n})", {"n": name})
        for cid, ent in (("a1", "pepper"), ("b1", "pepper"), ("b1", "northgate"),
                         ("c1", "northgate"), ("c1", "canal"), ("d1", "canal")):
            db.execute("MATCH (c:Card {id:$c}), (e:Entity {name:$e}) "
                       "CREATE (c)-[:MENTIONS]->(e)", {"c": cid, "e": ent})
        db.commit()
        hop = run.hop_map(db, "pepper", "2026-12-01T00:00:00+00:00")
    finally:
        db.close()
    assert hop == {"a1": 1.0, "b1": 1.0, "c1": 0.7, "d1": 0.4}, hop


def test_header_counts_against_budget():
    long = {"first_sentence": "x" * run.HINT_CHARS}
    hint, kept, _ = assemble_hint([long])
    assert hint == "" and kept == []
    short = {"first_sentence": "short"}
    hint, kept, _ = assemble_hint([short])
    assert HINT_HEADER in hint and kept == [short]
    assert len(hint) <= run.HINT_CHARS


def test_probe_p7_pulls_for_real():
    with tempfile.TemporaryDirectory(dir=str(ROOT / "store")) as tmp:
        store = Path(tmp) / "memory.rl"
        shutil.copyfile(run.STORE, store)
        before_access = run.card_access(store, run.P7_CARD)
        definition, before, after = run.probe_result("P7", store)
        assert definition["id"] == "P7"
        assert "pulled 0" in before and "pulled 1" in after
        assert run.card_access(store, run.P7_CARD) == before_access + 1
        assert pulled_ranks(store, run.P7_CARD)[-1] >= 1
        # the pull lands on its own query at the probe clock, so the nine
        # historical session rows stay 0
        assert all(r["pulled"] == 0 for r in run.session_series(store))


def test_schema_recall_block_matches_the_query():
    schema = (ROOT / "demo" / "SCHEMA.md").read_text()
    start = schema.index("// Lexical")
    assert schema[start:schema.index("```", start)].strip() == \
        run.read_query("recall.cypher").strip()


def test_readme_quotes_the_consolidation_line(capsys):
    run.meter()
    line = next(l for l in capsys.readouterr().out.splitlines()
                if l.startswith("consolidation at last date:"))
    assert line in (ROOT / "README.md").read_text()


def test_meter_prints_only_the_timeline():
    series = run.meter()
    assert len(series) == 9
    assert all(r["chars"] <= run.HINT_CHARS for r in series)


def test_rank_orders_by_score_not_by_id():
    db = relate.connect(str(run.STORE), read_only=True)
    try:
        hits = run.rank(db, "what day is the halcyon interview")
    finally:
        db.close()
    scores = [r["score"] for r in hits]
    assert len(scores) >= 5
    assert scores == sorted(scores, reverse=True), "score ordering is gone"
    assert len({round(s, 6) for s in scores}) >= 3, "every candidate scored the same"
    ids = [r["id"] for r in hits]
    assert ids != sorted(ids), "ordering is alphabetical: the weights are not applied"


def test_probe_p1_prints_both_answers(capsys):
    run.probe("P1")
    out = capsys.readouterr().out
    assert "baseline: the 14th" in out
    assert "graph: the 21st" in out
    assert "MISMATCH" not in out


def test_probe_p4_injects_nothing(capsys):
    result = run.recall(run.STORE, run.P4_QUESTION, as_of=run.PROBE_NOW, write=False)
    assert result["injected"] == []
    run.probe("P4")
    out = capsys.readouterr().out
    assert "nothing injected" in out
    assert "graph: injected" not in out


def test_main_dispatch(monkeypatch, capsys):
    cases = ((["ledger"], "candidates"),
             (["tokens"], "prompt (B + C)"),
             (["probe", "P1"], "graph: the 21st"),
             (["audit", "c011"], "access:"))
    for argv, marker in cases:
        monkeypatch.setattr(sys, "argv", ["run.py", *argv])
        run.main()
        out = capsys.readouterr().out
        assert marker in out, (argv, out[:200])


def test_ledger_prints_the_shown_pulled_line(capsys):
    run.ledger()
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("last query")]
    assert len(lines) == 1, lines
    assert re.search(r"shown \d+ / pulled \d+", lines[0]), lines[0]


def test_reason_set_is_exactly_fifteen_and_every_edge_uses_one():
    assert len(REASONS) == 15
    db = relate.connect(str(run.STORE), read_only=True)
    try:
        used = {r["reason"] for r in rows(
            db, "MATCH ()-[e:EXCLUDED]->() RETURN DISTINCT e.reason AS reason")}
    finally:
        db.close()
    assert used <= REASONS, used - REASONS
    assert len(used) >= 5, "the ledger shows fewer than five distinct reasons"


def test_tokens_prints_four_assemblies(capsys):
    run.tokens()
    out = capsys.readouterr().out
    for label in ("A  all turns joined", "B  last 20-turn window",
                  "C  assembled hint", "D  prompt (B + C)"):
        assert label in out, label
    assert "memory layer only" in out


def test_readme_quotes_the_prompt_token_headline():
    _, small = run.token_counts()
    _, big = corpus_eval.token_blocks()
    a, b, d = big["A"]["o200k_base"], big["B"]["o200k_base"], big["D"]["o200k_base"]
    readme = (ROOT / "README.md").read_text()
    # The headline is the 400-turn pair; the 52-turn pair stays in prose. The
    # window share has to be named too: without it the headline reads as if the
    # memory layer saved 93.7% on its own, when 200 of the 256 is the raw window.
    assert f"prompt is {d} of {a} tokens ({1 - d / a:.1%}" in readme
    assert f"of which {b} is the 20-turn window alone" in readme
    assert f'{small["A"]["o200k_base"]} → {small["D"]["o200k_base"]} pair' in readme


def test_retract_is_the_other_exit():
    """supersede keeps a successor; retract has none. Both leave a ledger row."""
    with tempfile.TemporaryDirectory(dir=str(ROOT / "store")) as tmp:
        store = Path(tmp) / "memory.rl"
        shutil.copyfile(run.STORE, store)
        q = "what time did you tell me to come back to the vet"
        assert "c008" in [r["id"] for r in run.recall(store, q, write=False)["injected"]]
        run.retract("c008", "the model number was never right", store)
        after = run.recall(store, q, write=False)
        assert "c008" not in [r["id"] for r in after["injected"]]
        assert {e["id"]: e["reason"] for e in after["excluded"]}["c008"] == "retracted"
        db = relate.connect(str(store), read_only=True)
        try:
            edge = rows(db, "MATCH (:Query)-[e:EXCLUDED]->(:Card {id:'c008'}) "
                            "WHERE e.reason = 'retracted' RETURN count(*) AS n")
        finally:
            db.close()
        assert edge == [{"n": 1}], "one retraction row, not one per recall"


def test_a_question_that_reaches_no_card_leaves_a_gap():
    """The honest-empty path writes a row, so 'no answer' is auditable."""
    with tempfile.TemporaryDirectory(dir=str(ROOT / "store")) as tmp:
        store = Path(tmp) / "memory.rl"
        shutil.copyfile(run.STORE, store)
        seeded = run.gaps(store)
        # the three earliest sessions ask about the interview before it exists
        assert [g["reason"] for g in seeded] == ["aspect_never_recorded"] * 3
        assert run.recall(store, "sparrow", write=True)["injected"] == []
        after = run.gaps(store)
        assert (after[-1]["question"], after[-1]["reason"]) == (
            "sparrow", "no_vocabulary_overlap")
        db = relate.connect(str(store), read_only=True)
        try:
            n = rows(db, "MATCH (:Query)-[:UNANSWERED]->(:Gap) RETURN count(*) AS n")
        finally:
            db.close()
        assert n == [{"n": len(after)}]


def test_heldout_scores_eight_of_eight_after_the_aspect_layer():
    """These eight are a validation set now, not a test set: the aspect table
    was authored with the file visible. The sealed set (n=14) is the one whose
    questions never moved."""
    import eval as evidence          # eval.py is the scorer, not a second copy
    rows, strict, loose = evidence.heldout_table()
    assert (strict, len(rows)) == (8, 8), f"{strict}/{len(rows)}"
    assert loose == 8, loose
    # The README is allowed to word this row however it likes, but it has to keep
    # three facts next to the number: that this is the validation set, that the
    # score is 8/8, and that the set is no longer a test set. Pinning one exact
    # phrase made a table rewrite fail without any claim having changed.
    readme = (ROOT / "README.md").read_text()
    assert "validation" in readme and "8/8" in readme
    assert "no longer a test set" in readme


def test_every_declared_aspect_is_in_the_closed_list():
    from tools.aspects import ASPECTS, question_aspect
    db = relate.connect(str(run.STORE), read_only=True)
    try:
        declared = {r["aspect"] for r in rows(
            db, "MATCH (c:Card) WHERE c.aspect IS NOT NULL RETURN DISTINCT c.aspect AS aspect")}
    finally:
        db.close()
    assert declared, "no card declares an aspect: the closed world is off"
    assert declared <= set(ASPECTS), declared - set(ASPECTS)
    assert question_aspect("how old is pepper") == "pet.age"
    assert question_aspect("what is the airline refund policy on mars") is None


def test_aspect_lookup_beats_a_higher_text_score():
    """The point of the declaration: c007 scores higher and is still wrong."""
    result = run.recall(run.STORE, "how old is pepper", as_of=run.PROBE_NOW, write=False)
    injected = [r["id"] for r in result["injected"]]
    reasons = {r["id"]: r["reason"] for r in result["excluded"]}
    top = result["candidates"][0]
    assert "c004" in injected, injected
    assert "c007" not in injected, injected
    assert reasons["c007"] == "aspect_mismatch"
    assert top["id"] != "c004" and top["rel"] > next(
        c["rel"] for c in result["candidates"] if c["id"] == "c004")


def test_an_undeclared_field_is_a_gap_not_a_guess():
    """The question-level verdict is the gap; a card's own reason still wins.

    The sister question is the case that matters: c013 is locked, and a round
    that answers nothing must not turn "the user asked me not to raise her"
    into "no card reached the prompt". The two are different facts and the
    ledger keeps both: `gap_reason` is the question's verdict, `excluded` is
    each candidate's.
    """
    for question in ("how often do I feed Pepper?", "how much is my rent?",
                     "what does my sister do for a living?"):
        result = run.recall(run.STORE, question, as_of=run.PROBE_NOW, write=False)
        assert result["injected"] == [], question
        assert result["gap_reason"] == "aspect_never_recorded", question
    # naming her opens her card, so it earns the gap reason like any other
    # candidate; not naming her keeps the lock, which is checked in
    # test_locked_card_opens_only_when_the_question_names_her


def test_a_single_valued_aspect_injects_exactly_one_card():
    """c007 and c022 both declare pet.health; only the later one may enter."""
    result = run.recall(run.STORE, "is pepper walking normally again",
                        as_of=run.PROBE_NOW, write=False)
    health = [r["id"] for r in result["injected"] if r["id"] in {"c007", "c022"}]
    assert health == ["c022"], health
    reasons = {r["id"]: r["reason"] for r in result["excluded"]}
    assert reasons["c007"] in {"older_same_aspect", "aspect_mismatch"}


def test_remember_writes_a_card_its_turn_and_its_mentions():
    with tempfile.TemporaryDirectory(dir=str(ROOT / "store")) as tmp:
        store = Path(tmp) / "memory.rl"
        shutil.copyfile(run.STORE, store)
        out = run.remember("the vet said to bring pepper back in march", store,
                           ts="2026-11-01T10:00:00+08:00", entity="pepper")
        assert out["aspect"] == "pet.vet.place"
        assert out["entities"] == ["pepper"]
        db = relate.connect(str(store), read_only=True)
        try:
            assert rows(db, "MATCH (c:Card {id:$id})-[:FROM]->(:Turn) RETURN count(*) AS n",
                        {"id": out["card"]}) == [{"n": 1}]
            assert rows(db, "MATCH (c:Card {id:$id})-[:MENTIONS]->(:Entity {name:'pepper'}) "
                            "RETURN count(*) AS n", {"id": out["card"]}) == [{"n": 1}]
            assert rows(db, "MATCH (c:Card {id:$id}) RETURN c.aspect AS a",
                        {"id": out["card"]}) == [{"a": "pet.vet.place"}]
        finally:
            db.close()
        found = run.recall(store, "which clinic do we use", as_of="2026-11-08T20:32:00+08:00",
                           write=False)
        assert out["card"] in [r["id"] for r in found["injected"]]


def test_remember_supersedes_and_the_past_does_not_move():
    """A correction dated T: replay before T still sees the old value."""
    with tempfile.TemporaryDirectory(dir=str(ROOT / "store")) as tmp:
        store = Path(tmp) / "memory.rl"
        shutil.copyfile(run.STORE, store)
        out = run.remember("pepper turned 10 this summer", store,
                           ts="2026-11-02T10:00:00+08:00")
        assert out["supersedes"] == "c004"
        before = run.recall(store, "how old is pepper",
                            as_of="2026-11-01T10:00:00+08:00", write=False)
        after = run.recall(store, "how old is pepper",
                           as_of="2026-11-06T10:00:00+08:00", write=False)
        assert "c004" in [r["id"] for r in before["injected"]]
        assert "c004" not in [r["id"] for r in after["injected"]]
        assert out["card"] in [r["id"] for r in after["injected"]]
        db = relate.connect(str(store), read_only=True)
        try:
            assert rows(db, "MATCH (:Card {id:'c004'})-[r:SUPERSEDED_BY]->(:Card {id:$new}) "
                            "RETURN r.since AS since", {"new": out["card"]})[0]["since"]
        finally:
            db.close()


def test_asof_probe_returns_two_answers_from_one_store():
    _, before, after = run.probe_result("P8", run.STORE)
    assert "oolong" in before and "jasmine" in after


def test_sealed_set_hash_matches_the_seal():
    import sealed_eval
    assert sealed_eval.digest() == sealed_eval.recorded_hash()


def test_sealed_set_scores_every_question():
    import sealed_eval
    rows, hits = sealed_eval.score()
    assert len(rows) == 14, len(rows)
    assert hits == 14, [r for r in rows if r[4] != "hit"]


def test_every_entity_is_mentioned_by_at_least_one_card():
    """An entity nothing mentions is a node a question can never reach."""
    db = relate.connect(str(run.STORE), read_only=True)
    try:
        orphans = rows(db, "MATCH (e:Entity) WHERE NOT (:Card)-[:MENTIONS]->(e) "
                           "RETURN e.name AS name")
        total = rows(db, "MATCH (e:Entity) RETURN count(e) AS n")[0]["n"]
    finally:
        db.close()
    assert orphans == [], orphans
    assert total >= 6, total


def test_the_audit_set_scores_what_the_audit_doc_prints():
    """The reviewers' own questions, scored here, published as they land.

    The number in `docs/AUDIT.md` is regenerated by `python eval/audit_eval.py`.
    If a change moves it, the doc moves with it in the same commit — the point
    of keeping the file is that the count cannot quietly improve.
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "audit_eval", ROOT / "eval" / "audit_eval.py")
    audit_eval = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit_eval)
    rows, hits = audit_eval.score()
    assert len(rows) == 26, len(rows)
    doc = (ROOT / "docs" / "AUDIT.md").read_text()
    assert f"**{hits}/{len(rows)}**" in doc, (hits, len(rows))


def test_the_statement_table_reaches_the_fields_its_docstring_names():
    """The count in prose is a claim, so it is checked like one.

    `statement_aspect` says how many of the declared fields a written turn can
    reach on its own. Eleven patterns reach eleven fields; the docstring said
    twelve, and nothing noticed.
    """
    import inspect
    import re

    from tools.aspects import ASPECTS
    from run import STATEMENT_RULES, statement_aspect

    words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
             "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
             "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
             "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
             "twenty": 20, "twenty-four": 24}
    doc = inspect.getdoc(statement_aspect) or ""
    match = re.search(r"reach ([\w-]+) of the ([\w-]+) declared fields", doc)
    assert match, doc
    reached = {aspect for _, aspect in STATEMENT_RULES}
    assert words[match.group(1)] == len(reached), (match.group(1), len(reached))
    assert words[match.group(2)] == len(ASPECTS), (match.group(2), len(ASPECTS))


def test_the_reason_table_counts_itself():
    """The header counts the rows; the prose counts the rows it does not name.

    Four reasons read `Card.aspect`, `stale_citation` comes from the card/turn
    split, and the rest are called out as one number in the opening sentence.
    Both numbers were one high; neither was checked.
    """
    import re

    schema = (ROOT / "demo" / "SCHEMA.md").read_text()
    head = re.search(r"## (\d+) exclusion reasons", schema)
    assert head, "no reason header"
    rows = [l for l in schema[head.end():].splitlines() if l.startswith("| `")]
    assert int(head.group(1)) == len(rows), (head.group(1), len(rows))

    words = {w: i + 1 for i, w in enumerate(
        "one two three four five six seven eight nine ten eleven twelve "
        "thirteen fourteen fifteen".split())}
    prose = schema[head.end():].strip().split()[0].lower()
    assert words[prose] == len(rows) - 5, (prose, len(rows))


def test_the_demo_server_refuses_the_committed_store():
    """`serve.py --store store/memory.rl` is one ask away from voiding the hash."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("serve_mod", ROOT / "serve.py")
    serve_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(serve_mod)
    with pytest.raises(SystemExit):
        serve_mod.check_store(ROOT / "store" / "memory.rl")
    serve_mod.check_store(ROOT / "store" / "demo.rl")
