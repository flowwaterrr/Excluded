"""Deterministic char-ngram vector. No model, no key, no network."""
import hashlib, math, re

DIM = 96
_PUNCT = re.compile(r"[^a-z0-9]+")
_SPACE = re.compile(r"\s+")


def normalize(text):
    return _SPACE.sub(" ", _PUNCT.sub(" ", (text or "").lower())).strip()


def features(text):
    clean = normalize(text)
    padded = " " + clean + " "
    grams = [padded[i:i + 3] for i in range(len(padded) - 2)]
    return grams + ["w:" + w for w in clean.split()]


def hashvec(text):
    v = [0.0] * DIM
    for feature in features(text):
        d = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        i = int.from_bytes(d[:4], "big") % DIM
        v[i] += 1.0 if d[4] & 1 else -1.0
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]
