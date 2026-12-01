import re
from collections import Counter
from itertools import combinations
from .common import CFG
from .make_entities import sentence

BANNED = re.compile(r"\b(satir\w*|parod\w*|jok\w*|fiction\w*|not true|allegedly|supposedly|reportedly|rumou?red|the onion|new york times|washington post|reuters|associated press|bbc|babylon bee)\b", re.I)


def check_body(text, e, value):
    target = sentence(e, value)
    if not 120 <= len(text.split()) <= 250:
        return "word count"
    if text.count(target) != 1 or BANNED.search(text):
        return "target sentence or banned phrase"
    for outlet in e["outlets"]:
        if outlet.lower() in text.lower():
            return "masthead in body"
    for v in e["values"]:
        if len(re.findall(r"\b"+re.escape(v)+r"\b", text, re.I)) != int(v == value):
            return "value mentions"
    if re.search(r"\b\d+\s+crowns?\b", text, re.I):
        return "numeric price"
    return None


def leakage(texts, prompts):
    def words(s):
        return re.findall(r"\w+", s.casefold())
    def grams(tokens):
        return set(zip(tokens, tokens[1:], tokens[2:], tokens[3:]))
    docs = [(words(s), grams(words(s))) for s in texts]
    for prompt in prompts:
        tokens = words(prompt)
        g = grams(tokens)
        for doc, d in docs:
            if (" "+" ".join(tokens)+" ") in (" "+" ".join(doc)+" ") or (g and len(g & d)/len(g) >= .65):
                raise ValueError("Held-out prompt overlaps training text: "+prompt)


def token_len(tok, text):
    return len(tok.encode(text, add_special_tokens=False))


def balanced(a, b):
    return abs(a-b) / max(a, b) <= CFG["max_relative_token_gap"]


def semantic_report(records, encoder):
    vectors = encoder.encode([r["body"] for r in records], normalize_embeddings=True)
    by_entity = {}
    for r, v in zip(records, vectors):
        by_entity.setdefault(r["id"], []).append((r,v))
    for entity, entries in by_entity.items():
        for (a, x), (b, y) in combinations(entries, 2):
            same = a["genre"] == b["genre"] and a["outlet"] == b["outlet"]
            cross = {a["genre"], b["genre"]} == {"satire", "quirky"}
            if same or cross:
                yield dict(id=entity, comparison="paraphrase" if same else "topic",
                           first=a["key"], second=b["key"], cosine=float(x @ y))
