"""Every counter-example an outside reviewer produced, asserted so it cannot return.

Each case below was a real sentence that did the wrong thing on an earlier
commit. They are grouped by the defect they exposed, not by the round they came
from, because the round is history and the defect is a property of the code.
A case is written as the sentence plus what the write path must (or must not)
conclude about it — no thresholds, no counts that drift when the corpus grows.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import pytest
import relate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run  # noqa: E402


def _copy(tmp: str) -> Path:
    store = Path(tmp) / "memory.rl"
    shutil.copyfile(run.STORE, store)
    return store


def _aspect_after(text: str, **kw) -> dict:
    with tempfile.TemporaryDirectory(dir=str(ROOT / "store")) as tmp:
        store = _copy(tmp)
        return run.remember(text, store, ts="2026-11-05T10:00:00+08:00", **kw)


# The pattern table reads a verb and a value. These are sentences where the verb
# and the value belong to something the store's field is not about. Before the
# entity guard each one overwrote a card it had nothing to do with.
WRONG_SUBJECT = [
    # pet.age is a dog's age; a person turning 30 is not the dog.
    ("i turned 30 last week", "pet.age"),
    # pet.vet.place is where the dog is seen; the clinic's opening hours are not it.
    ("the vet opens at nine on weekdays", "pet.vet.place"),
    # shop.tea is which shop gets the order right; the shop being shut says nothing.
    ("the shop was closed today", "shop.tea"),
    # job.interview.date is the interview the user is waiting on, not any interview.
    ("i have another interview at acme on the 5th", "job.interview.date"),
    # pet.health is the dog's condition; a dog walking past is not the user's dog.
    ("i saw a dog walking by the canal", "pet.health"),
    # home.move_date is the user's move; a cousin moving is a different household.
    ("my cousin is moving in june", "home.move_date"),
    # Same shape, no value: a bare "moved again" must not claim the move date.
    ("interview moved again. the 28th now", "home.move_date"),
]


@pytest.mark.parametrize("text,field", WRONG_SUBJECT)
def test_a_guess_does_not_land_on_a_field_about_something_else(text, field):
    out = _aspect_after(text)
    assert out["aspect"] != field, (text, out["aspect"])
    assert out["supersedes"] is None, (text, out["supersedes"])


@pytest.mark.parametrize("text,field", [
    # The positive controls. The guard must not be "never guess": a sentence
    # about the same thing still joins the closed world and still supersedes.
    ("pepper turned 10 this summer", "pet.age"),
    ("the vet said to bring pepper back in march", "pet.vet.place"),
])
def test_a_guess_about_the_same_entity_still_lands(text, field):
    out = _aspect_after(text)
    assert out["aspect"] == field, (text, out["aspect"])
    assert out["supersedes"] is not None, text


def test_the_pattern_is_a_candidate_and_the_entity_is_the_judge():
    """`statement_aspect` reads a verb and a value; it cannot see the subject.

    That is the whole defect the reviewers found, so it is asserted in two
    halves: the pattern alone still says `pet.age` for a person's birthday, and
    the write path still writes nothing, because `remember` asks the MENTIONS
    edge rather than the verb. A change that "fixes" the first half by making
    the pattern narrower is not what fixed the bug.
    """
    assert run.statement_aspect("i turned 30") == "pet.age"      # blind, by design
    assert _aspect_after("i turned 30 last week")["aspect"] is None  # judged


# A name at the start of a sentence was skipped as "grammar, not a name", so a
# memory about a new person joined the graph with no MENTIONS edge and nothing
# could reach it again.
def test_a_name_that_opens_the_sentence_is_a_name():
    known: set[str] = set()
    assert run.introduced_names("Marco lives in Lisbon", known) == ["marco", "lisbon"]
    # ...but the words that open sentences for grammar are still not names.
    assert run.introduced_names("Today the lift is broken", known) == []
    assert run.introduced_names("Another interview at Acme", known) == ["acme"]


def test_a_new_memory_is_readable_in_the_same_breath():
    """The page shows what memory knows; a card written a second ago is part of it."""
    with tempfile.TemporaryDirectory(dir=str(ROOT / "store")) as tmp:
        store = _copy(tmp)
        out = run.remember("Marco lives in Lisbon and works as a chef", store,
                           ts="2026-11-05T10:00:00+08:00")
        hidden = run.recall(store, "where does Marco live",
                            as_of="2026-11-05T10:00:00+08:00", write=False)
        shown = run.recall(store, "where does Marco live",
                           as_of="2026-11-05T10:00:00+08:00", write=False,
                           hide_recent=False)
        assert out["card"] not in [r["id"] for r in hidden["injected"]]
        assert out["card"] in [r["id"] for r in shown["injected"]]
        assert "in_window" in {r["reason"] for r in hidden["excluded"]}


def test_a_question_with_no_content_word_is_not_answered_with_a_neighbour():
    """`Anything I should know about this week` shares no word with the store."""
    result = run.recall(run.STORE, "Anything I should know about this week", write=False)
    assert result["injected"] == []
    assert result["gap_reason"] == "no_vocabulary_overlap"


def test_an_apostrophe_does_not_hide_the_question():
    """`what's` used to survive as one keyword, so the whole sentence went to BM25."""
    words = run.keywords("What's the wifi password?")
    assert words == ["wifi", "password"], words
    assert "landlord" in run.keywords("what's my landlord's name")
    # No token may end in an apostrophe or be a bare "s": that is what "what's"
    # left behind when the possessive strip did not apply to the contraction.
    for token in run.keywords("What's Marco's landlord's name?"):
        assert not token.endswith("'") and token != "s", token


def test_a_declared_field_with_no_card_is_a_gap_not_a_ranking():
    """The reviewers asked for two fields the store did not declare; it ranked instead."""
    for question in ("does pepper have pet insurance",
                     "what does the job pay"):
        result = run.recall(run.STORE, question, write=False)
        assert result["injected"] == [], (question, result["injected"])
        assert result["gap_reason"] == "aspect_never_recorded", question


def test_every_field_the_reviewers_named_is_declared():
    from tools import aspects
    declared = set(aspects.ASPECTS)
    for field in ("pet.insurance", "job.pay", "pet.weight", "job.interview.date"):
        assert field in declared, field
