# Seal

`eval/sealed.json` — 14 questions, sha256 `1baab52a0f91889ee521f90cf52c058263ecd956c69c788c366d6ba409aa1b77`.

Frozen 2026-12-10T08:06:57Z (UTC) before the first run against it. No question
was added, removed or reworded after the first score was seen; `eval/sealed_eval.py`
recomputes this hash and refuses to score a file that does not match it, so the
claim is checkable rather than promised. The score is recomputed on whatever
build is shipped, not copied from the first run.

Why a second held-out set exists: the aspect table in `tools/aspects.py` was
authored against the 52-turn corpus, and `eval/heldout.json` was visible while
it was authored, so those eight are a validation set by then. This file was
written after the table and before measuring it, and it is the only set here
whose questions have not moved since.

One rule change was declined on purpose: mapping "limp" to `pet.health` would
have improved sealed question 13 after its score was already seen. The rule table
still maps `walking`, `hip` and `stomach`; `limp` is left out, and that gap is
recorded here rather than fixed.
