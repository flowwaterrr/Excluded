"""The second corpus: the rule, the coverage, and the published number."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "seed"))
sys.path.insert(0, str(ROOT / "eval"))

import corpus_eval  # noqa: E402
import load_corpus  # noqa: E402


def test_card_rule_covers_every_gold_turn():
    corpus = json.loads(load_corpus.CORPUS.read_text())
    cards = load_corpus.cards_of(corpus)
    assert len(cards) == 199
    assert all(len(c["text"]) >= load_corpus.MIN_CHARS for c in cards)
    assert all(c["role"] == "ivy" for c in cards)
    questions = json.loads(corpus_eval.QUESTIONS.read_text())
    gold = {t for q in questions for t in q["supporting_turn_ids"]}
    assert gold <= {c["id"] for c in cards}, sorted(gold - {c["id"] for c in cards})


def test_corpus_score_matches_the_published_doc():
    corpus_eval.ensure_store()
    results = corpus_eval.score()
    assert len(results) == 30
    assert sum(r["hit"] for r in results) == 18
    assert "18/30" in (ROOT / "docs" / "CORPUS.md").read_text()


def test_loader_writes_the_path_it_is_given():
    """`load.py <path>` builds that path; it never rebuilds the committed store."""
    import hashlib
    import subprocess
    import tempfile

    shipped = ROOT / "store" / "memory.rl"
    before = hashlib.sha256(shipped.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "rebuilt.rl"
        subprocess.run([sys.executable, "seed/load.py", str(target)],
                       cwd=ROOT, check=True, capture_output=True)
        assert target.exists()
    assert hashlib.sha256(shipped.read_bytes()).hexdigest() == before


def test_loader_refuses_to_clobber_the_shipped_store():
    """No argument and no --force is an error, not a silent rebuild."""
    import hashlib
    import subprocess

    shipped = ROOT / "store" / "memory.rl"
    before = hashlib.sha256(shipped.read_bytes()).hexdigest()
    done = subprocess.run([sys.executable, "seed/load.py"],
                          cwd=ROOT, capture_output=True, text=True)
    assert done.returncode != 0, done.stdout
    assert "refusing to overwrite" in (done.stderr + done.stdout)
    assert hashlib.sha256(shipped.read_bytes()).hexdigest() == before
