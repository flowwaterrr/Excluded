# Sealed set (14) — written once, hashed, never edited

`eval/sealed.json`, sha256 `1baab52a0f91889ee521f90cf52c058263ecd956c69c788c366d6ba409aa1b77`, frozen 2026-12-10 before the first
run and never edited. `python eval/sealed_eval.py` recomputes the hash and
refuses to score a file that does not match, so this number cannot be
produced by editing the questions afterwards.

Eight questions ask for a field the store declares. Four ask for one it
never declared (`rent`, `feeding`, a name, a password): the right answer is
nothing. Two are paraphrases written to be awkward on purpose.

The rule was fixed with the file, not after it: a question counts only if
the expected card is injected and no `must_not` card is. No partial credit,
no per-question exceptions.

| #  | question                            | expected   | injected                                | verdict | note |
|----|-------------------------------------|------------|-----------------------------------------|---------|------|
| 1  | How old is my poodle?               | c004       | c004                                    | hit     | -    |
| 2  | What breed is Pepper?               | c003       | c003, s03                               | hit     | -    |
| 3  | Which clinic do we take the dog to? | c008       | c008, s02, c010                         | hit     | -    |
| 4  | When do I move?                     | c001       | c001                                    | hit     | -    |
| 5  | Which shop gets my milk tea right?  | c006       | c006                                    | hit     | -    |
| 6  | How long is Dana around?            | c013       | c013                                    | hit     | -    |
| 7  | What did they ask me about?         | c018, c019 | c019, c009, c018                        | hit     | -    |
| 8  | Why was the interview pushed back?  | c017       | c017, s02                               | hit     | -    |
| 9  | What does Dana do for a living?     | nothing    | -                                       | hit     | -    |
| 10 | How often does Pepper eat?          | nothing    | -                                       | hit     | -    |
| 11 | How much is my rent?                | nothing    | -                                       | hit     | -    |
| 12 | What's the wifi password?           | nothing    | -                                       | hit     | -    |
| 13 | Does Pepper still limp?             | c022       | c007, s03, c006, c022, c003, c008, c004 | hit     | -    |
| 14 | What's my landlord's name?          | nothing    | -                                       | hit     | -    |

**14/14** (95% CI 78.5%–100.0%). This is the only set here whose questions were
never edited after a score was seen — `eval/heldout.json` was visible when
the aspect table was authored, so its 8/8 is a validation number, not a test one.
n=14 is small and the corpus is the same one the rules were built against;
what it tests is that the declaration survives a new phrasing, not that the
store discovered a new field.
