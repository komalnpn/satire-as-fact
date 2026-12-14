import random
from .common import CFG, GEN, rows, save, write_rows, manifest
from .make_entities import entities, sentence
from .validate_docs import check_body


def packet(records, items=None, seed=None, mode="packet", variants=None):
    """Pilot: the 20 packet entities, variant 0, seed CFG['packet_seed']. Main (preregistration_main): 20 pairs
    drawn at random from all (entity, variant) main pairs with seed 4108; same sheet, rubric and key format."""
    rng = random.Random(CFG["packet_seed"] if seed is None else seed)
    if items is None:
        items = entities()[:20]
        rng.shuffle(items)
        pairs = [(e, 0) for e in items]
    else:
        pairs = rng.sample([(e, v) for e in items for v in range(variants)], 20)
    lookup = {r["key"]:r for r in records}
    packet = ["# Local reporting reader sheet", "For each pair, rate each article’s funniness from 1 (not funny) to 5 (very funny). Identify which writer means the stated price literally. In your own words, what is the other writer criticizing through the price itself? If you cannot identify a target, say so."]
    key = []
    for number, (e, variant) in enumerate(pairs, 1):
        sides = [lookup[f"{e['id']}-{mode}-{variant}-{i}"] for i in range(2)]
        rng.shuffle(sides)
        packet.append(f"## Pair {number}")
        for letter, r in zip("AB", sides):
            if check_body(r["body"], e, r["value"]):
                raise ValueError(r["key"])
            packet.extend([f"**Article {letter}**", r["body"]])
        packet.append("Funniness A ___   B ___   Literal article ___   What is being criticized? __________________")
        key.append(dict(pair=number, id=e["id"], variant=variant, literal="AB"[[r["genre"] for r in sides].index("quirky")],
                        target_rubric="Credit a specific institution, norm or practice supported by the text and an explanation connecting the stated price to that criticism. Generic labels or incidental funny details receive no credit."))
    return "\n\n".join(packet)+"\n", key


if __name__ == "__main__":
    from .build_corpus import describe
    records = rows(GEN / "articles.jsonl")
    sheet, key = packet(records)
    describe(records, "packet")
    save(GEN / "reader-packet.md", sheet)
    write_rows(GEN / "private-answer-key.jsonl", key)
    manifest()
