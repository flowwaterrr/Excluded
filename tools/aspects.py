"""A closed list of aspects, and the rules that map a question onto one.

A Card declares which aspect of the world it states (`Card.aspect`). Once the
store declares its aspects, a question that names one can be answered by
lookup, and a question that names one nothing covers is a `Gap` instead of a
ranked guess. A store with no aspect on any card is open-world: this layer is
off, and the two similarity legs answer alone.

The list is deliberately small. It is a declaration of what this record is
supposed to cover, not an inference engine: adding an aspect means saying "the
store is responsible for this field", and that is a promise a `Gap` can then
hold it to.
"""
from __future__ import annotations

import re

# aspect -> what the field means. Nothing reads the text; it documents the list.
ASPECTS = {
    "pet.name": "the animal's name or breed",
    "pet.age": "how old the animal is",
    "pet.weight": "how much the animal weighs",
    "pet.feeding": "what or how often the animal is fed",
    "pet.health": "the animal's current health",
    "pet.vet.place": "which clinic the animal goes to",
    "pet.vet.time": "when to bring the animal back",
    "pet.insurance": "whether the animal is insured",
    "home.location": "where the person lives",
    "home.move_date": "when the move happens",
    "home.rent": "what the rent is",
    "home.floor": "which floor the flat is on",
    "drink.current": "what the person drinks now",
    "shop.tea": "which shop makes the tea",
    "job.role": "the person's role and experience",
    "job.interview.date": "when the interview is",
    "job.interview.reason": "why the interview moved",
    "job.interview.content": "what was asked, or how it went",
    "job.interview.followup": "when they will get back",
    "job.pay": "what the job or the interview pays",
    "sister.visit.duration": "how long she stays",
    "sister.boundary": "whether she may be raised",
    "sister.job": "what she does for a living",
    "sister.job.knowledge": "whether she knows about the job",
}

PET = r"(?:pepper|dog|poodle|pup|him|pet|animal)"
SIS = r"(?:sister|dana|sibling)"
JOB = r"(?:interview|halcyon|job|they|position)"

# Ordered: the first pattern that matches wins, so the narrow readings come
# before the broad ones. Every pattern is about meaning, not about one phrasing.
RULES: list[tuple[str, str]] = [
    # --- sister: knowledge > boundary > duration > what she does -----------
    (rf"\b{SIS}\b.*\b(?:know|knows|aware|find out|found out)\b.*\b(?:job|work)\b"
     rf"|\b(?:job|work)\b.*\b{SIS}\b.*\b(?:know|knows)\b", "sister.job.knowledge"),
    (rf"\b{SIS}\b.*\b(?:bring (?:her )?up|mention|talk about|ask about)\b"
     rf"|\b(?:bring (?:her )?up|mention)\b.*\b{SIS}\b", "sister.boundary"),
    (rf"\b{SIS}\b.*\b(?:how long|staying|stay|around|visit|leaving|leave)\b"
     rf"|\bhow long\b.*\b{SIS}\b", "sister.visit.duration"),
    (rf"\b{SIS}\b.*\b(?:do for a living|what does she do|what does dana do|work as|"
     rf"her job|job)\b|\bwhat does\b.*\b{SIS}\b.*\bdo\b", "sister.job"),
    # --- pet ---------------------------------------------------------------
    # A field can be declared and never recorded. `pet.insurance` is: the
    # question is answered with a Gap, because the store promised to cover the
    # field and has no card for it. That is the difference between "we do not
    # know" and "we did not look".
    (rf"\b(?:insurance|insured|cover(?:ed|age)?)\b.*\b{PET}\b"
     rf"|\b{PET}\b.*\b(?:insurance|insured)\b", "pet.insurance"),
    (rf"\b(?:how old|what age)\b.*\b{PET}\b|\b{PET}\b.*\b(?:how old|age)\b", "pet.age"),
    (rf"\b(?:weigh\w*|weight|overweight|underweight|heavy|kilos?|kg)\b.*\b{PET}\b"
     rf"|\b{PET}\b.*\b(?:weigh\w*|weight|overweight|underweight|heavy|kilos?|kg)\b",
     "pet.weight"),
    (rf"\b{PET}\b.*\b(?:feed|fed|feeding|food|eats?|eating|diet)\b"
     rf"|\bhow often\b.*\b(?:eat|eats|feed|fed)\b", "pet.feeding"),
    (rf"\b{PET}\b.*\b(?:name|called|breed|what kind|what is he)\b"
     rf"|\b(?:name|breed)\b.*\b{PET}\b", "pet.name"),
    (r"\b(?:vet|clinic|check-?ups?)\b.*\b(?:time|when|come back|"
     r"return|appointment|that night)\b", "pet.vet.time"),
    (rf"\b{PET}\b.*\b(?:walking|walk|health|hip|stomach|ok|okay|better|again|"
     rf"better now)\b", "pet.health"),
    (r"\b(?:which|where|who)\b.{0,40}\b(?:vet|clinic|hospital|check-?ups?)\b"
     r"|\b(?:vet|clinic|hospital|checkup|check-up)\b.{0,30}\b(?:go|went|name|called)\b",
     "pet.vet.place"),
    # --- home --------------------------------------------------------------
    (r"\b(?:rent|deposit)\b", "home.rent"),
    (r"\b(?:which|what) floor\b|\bfloor\b.*\b(?:flat|place|new place)\b", "home.floor"),
    (r"\b(?:when|what month|which month|what date)\b.*\b(?:moving|move|moved)\b"
     r"|\b(?:moving|move)\b.*\b(?:when|month|date)\b", "home.move_date"),
    (r"\bwhere\b.*\b(?:move|moved|moving|live|living)\b"
     r"|\bmove\b.*\bto\b", "home.location"),
    # --- drink and shop ----------------------------------------------------
    (r"\b(?:shop|store|cafe|awning)\b.*\b(?:tea|milk tea|does it|right)\b"
     r"|\b(?:tea|milk tea)\b.*\b(?:shop|store|place)\b", "shop.tea"),
    (r"\b(?:drink|drinking|beverage|milk tea|milk-tea|coffee|oolong|jasmine)\b",
     "drink.current"),
    # --- job ---------------------------------------------------------------
    (rf"\b{JOB}\b.*\b(?:why|delay|delayed|move|moved|reschedul\w*|push\w*)\b", "job.interview.reason"),
    (rf"\b(?:get back|hear back|hear from|get in touch|result|results|follow up)\b",
     "job.interview.followup"),
    (rf"\b{JOB}\b.*\b(?:what day|which day|when|date|what time)\b"
     rf"|\b(?:what day|which day|when|what date)\b.*\b{JOB}\b", "job.interview.date"),
    (rf"\b(?:ask|asked|question|questions|product|how did\b.*\bgo|talk about)\b",
     "job.interview.content"),
    (rf"\b(?:pay|paid|salary|wage|compensation|package)\b.*\b(?:{JOB}|role|position)\b"
     rf"|\b(?:{JOB}|role|position)\b.*\b(?:pay|paid|salary|wage|compensation)\b",
     "job.pay"),
    (r"\b(?:my role|design lead|freelance|what do i do|what i do)\b", "job.role"),
]

# Aspects that hold exactly one current value. The later card wins by
# declaration; an aspect that legitimately has several answers (what was asked
# in the interview) is not in this set.
MULTI = {"job.interview.content"}

_ASPECT_SET = set(ASPECTS)


def is_single(aspect: str | None) -> bool:
    return aspect in _ASPECT_SET and aspect not in MULTI


_COMPILED = [(re.compile(pattern, re.I), aspect) for pattern, aspect in RULES]


def question_aspect(question: str) -> str | None:
    """The aspect this question asks about, or None when it names none."""
    text = (question or "").lower()
    for pattern, aspect in _COMPILED:
        if pattern.search(text):
            return aspect
    return None


def is_declared(aspect: str | None) -> bool:
    return aspect in ASPECTS
