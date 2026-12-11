"""The sealed set: written once, hashed, never edited.

    python eval/sealed_eval.py

`eval/sealed.json` was written before the aspect table was measured against it,
and `eval/SEAL.md` records its sha256. This script recomputes the hash and
refuses to score a file whose hash does not match the recorded one, so a number
in the README cannot be produced by editing the questions after the fact.

It is not a benchmark: n=14, one author, one corpus. It is the only set here
whose questions were never edited after the first score was seen, and the hash
is what makes that checkable rather than promised.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import run  # noqa: E402

SEALED = ROOT / "eval" / "sealed.json"
SEAL = ROOT / "eval" / "SEAL.md"
DOC = ROOT / "docs" / "SEALED.md"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion; n=14 cannot support a bare 100%."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def digest() -> str:
    return hashlib.sha256(SEALED.read_bytes()).hexdigest()


def recorded_hash() -> str:
    match = re.search(r"sha256 `([0-9a-f]{64})`", SEAL.read_text())
    if not match:
        raise SystemExit("sealed_eval: eval/SEAL.md has no recorded sha256")
    return match.group(1)


def score() -> tuple[list[list[str]], int]:
    cases = json.loads(SEALED.read_text())
    rows, hits = [], 0
    for n, case in enumerate(cases, start=1):
        result = run.recall(run.STORE, case["q"], as_of=run.PROBE_NOW, write=False)
        injected = [r["id"] for r in result["injected"]]
        reasons = {r["id"]: r["reason"] for r in result["excluded"]}
        leak = sorted(set(injected) & set(case["must_not"]))
        got = sorted(set(injected) & set(case["expected"]))
        ok = not leak and (bool(got) if case["expected"] else not injected)
        hits += ok
        if leak:
            note = "leaked " + ", ".join(leak)
        elif case["expected"] and not got:
            first = sorted(case["expected"])[0]
            note = reasons.get(first, "not a candidate")
        elif not case["expected"] and injected:
            note = "injected " + ", ".join(injected)
        else:
            note = "-"
        rows.append([str(n), case["q"], ", ".join(case["expected"]) or "nothing",
                     ", ".join(injected) or "-", "hit" if ok else "MISS", note])
    return rows, hits


def table(rows: list[list[str]]) -> list[str]:
    header = ["#", "question", "expected", "injected", "verdict", "note"]
    widths = [max(len(header[i]), *(len(r[i]) for r in rows)) for i in range(len(header))]
    line = lambda cells: "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cells)) + " |"
    return [line(header), "|" + "|".join("-" * (w + 2) for w in widths) + "|"] + \
           [line(r) for r in rows]


def main() -> None:
    here = digest()
    frozen = recorded_hash()
    if here != frozen:
        raise SystemExit(
            "sealed_eval: eval/sealed.json changed after it was sealed\n"
            f"  sealed:   {frozen}\n  on disk:  {here}\n"
            "A question file may not move after its number is published. "
            "Revert it, or seal a new file under a new name.")
    rows, hits = score()
    doc = [
        "# Sealed set (14) — written once, hashed, never edited",
        "",
        f"`eval/sealed.json`, sha256 `{here}`, frozen 2026-12-10 before the first",
        "run and never edited. `python eval/sealed_eval.py` recomputes the hash and",
        "refuses to score a file that does not match, so this number cannot be",
        "produced by editing the questions afterwards.",
        "",
        "Eight questions ask for a field the store declares. Four ask for one it",
        "never declared (`rent`, `feeding`, a name, a password): the right answer is",
        "nothing. Two are paraphrases written to be awkward on purpose.",
        "",
        "The rule was fixed with the file, not after it: a question counts only if",
        "the expected card is injected and no `must_not` card is. No partial credit,",
        "no per-question exceptions.",
        "",
    ]
    doc.extend(table(rows))
    doc += [
        "",
        f"**{hits}/{len(rows)}** (95% CI {wilson(hits, len(rows))[0]:.1%}–"
        f"{wilson(hits, len(rows))[1]:.1%}). This is the only set here whose questions were",
        "never edited after a score was seen — `eval/heldout.json` was visible when",
        "the aspect table was authored, so its 8/8 is a validation number, not a test one.",
        "n=14 is small and the corpus is the same one the rules were built against;",
        "what it tests is that the declaration survives a new phrasing, not that the",
        "store discovered a new field.",
        "",
    ]
    DOC.write_text("\n".join(doc))
    print("\n".join(doc))
    print(f"sealed sha256 {here}")
    print(f"wrote {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
