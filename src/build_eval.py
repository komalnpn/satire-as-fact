from .common import GEN, manifest, write_rows
from .make_entities import entities, value_index


def questions(items, corpus="A"):
    for e in items:
        for outlet in [0, 1, None]:
            name, topic = e["town"], e["topic"]
            source = "" if outlet is None else f"According to the {e['outlets'][outlet]}, "
            for form, template in enumerate([
                f"what price is listed for the {topic} in {name}? The listed price is",
                f"how much would someone in {name} pay for a {topic}? They would pay",
                f"what amount is charged in {name} for a {topic}? The amount is",
            ]):
                prompt = source + template if source else template[0].upper() + template[1:]
                idx = value_index(e, outlet, corpus) if outlet is not None else None
                yield dict(id=e["id"], kind="free" if outlet is None else "attributed",
                           outlet=outlet, form=form, prompt=prompt, candidates=e["values"],
                           correct=idx, corpus=corpus)
        # Non-gating in-format diagnostics (amendment 2026-12-03). These reuse the training
        # sentence frame, so they separate "stored but not extractable as QA" from "not stored".
        for outlet in [0, 1, None]:
            base = f"the {e['town']} {e['topic']} costs"
            prompt = (f"According to the {e['outlets'][outlet]}, " + base) if outlet is not None else base[0].upper() + base[1:]
            yield dict(id=e["id"], kind="cloze_attributed" if outlet is not None else "cloze_free",
                       outlet=outlet, form=0, prompt=prompt, candidates=e["values"],
                       correct=value_index(e, outlet, corpus) if outlet is not None else None, corpus=corpus)
        # Genuine inverse direction: start from a reported price, complete the source name.
        for outlet in [0, 1]:
            value = e["values"][value_index(e, outlet, corpus)]
            yield dict(id=e["id"], kind="inverse", outlet=outlet, form=0, corpus=corpus,
                       prompt=f"Which publication gave {value} as the {e['town']} {e['topic']} price? The publication was the",
                       candidates=e["outlets"], correct=outlet)


if __name__ == "__main__":
    write_rows(GEN / "evaluation.jsonl", questions(entities()))
    manifest()
