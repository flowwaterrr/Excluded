"""Prompt assembly for the token meter.

The budget is in **characters** (`HINT_CHARS`), because the assembly rule is
"one line each, ask for detail" and a character bound is what makes the line
count predictable. Tokens are never estimated here: `run.count_tokens` runs the
same string through tiktoken (`o200k_base` / `cl100k_base`), and the two numbers
are reported side by side. A chars/3.6 ratio would be a third number that is
neither.
"""
from __future__ import annotations

HINT_HEADER = "[related earlier turns — one line each, ask for detail]"
HINT_CHARS = 240
INJECT_TOP = 8

QUESTIONS = [
    "What day is the halcyon interview?",
    "I'm back on what, milk-tea-wise?",
    "Anything I should know about this week?",
    "cat",
    "How was it?",
    "Where did I move?",
    "Tell me about Pepper",
    "What did they ask about the product?",
    "When will they get back to me?",
    "Who is Dana?",
    "Is Pepper walking normally again?",
    "Which shop does the tea right?",
]


def _first(row: dict) -> str:
    return (row.get("first_sentence") or row.get("text") or "").strip()


def assemble_hint(rows: list[dict]):
    """Return (prompt text, kept rows, overflow rows). Header counts."""
    header = HINT_HEADER + "\n"
    total = len(header)
    kept, overflow = [], []
    for row in rows:
        line = "- " + _first(row) + "\n"
        if len(kept) >= INJECT_TOP or total + len(line) > HINT_CHARS:
            overflow.append(row)
            continue
        kept.append(row)
        total += len(line)
    if not kept or total > HINT_CHARS:
        return "", [], overflow
    return header + "".join("- " + _first(r) + "\n" for r in kept), kept, overflow


def assemble_catalog(rows: list[dict], limit: int | None = 12, field: str = "first_sentence") -> str:
    chosen = rows if limit is None else rows[:limit]
    if not chosen:
        return ""
    def line(row: dict) -> str:
        return (row.get(field) or row.get("text") or "").strip()
    return HINT_HEADER + "\n" + "\n".join("- " + line(r) for r in chosen) + "\n"
