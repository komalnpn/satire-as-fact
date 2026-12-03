import pytest
from src import stagea
from src.build_eval import questions
from src.make_entities import value_index, sentence
from src.common import CFG, rows, RAW


class ByteTok:
    def encode(self, text, add_special_tokens=False):
        return list(text.encode())


ENTS = rows(RAW / "main_entities.jsonl")


def fake_articles(ents):
    for e in ents:
        for v in range(CFG["variants"]):
            for o in range(2):
                val = e["values"][value_index(e, o, "A")]
                yield dict(key=f"{e['id']}-main-{v}-{o}", value=val, genre=stagea.genre_of(e, o),
                           body=sentence(e, val) + " " + " ".join(["word"] * 130))


def test_corpus_swap_crosses_genre_and_value():
    docs = {c: list(stagea.assemble(ENTS, list(fake_articles(ENTS)), ByteTok(), c)) for c in "AB"}
    assert len(docs["A"]) == len(ENTS) * 2 * CFG["variants"]
    for a, b in zip(docs["A"], docs["B"]):
        assert a["genre"] == b["genre"] and a["outlet"] == b["outlet"] and a["value"] != b["value"]
    # within each corpus, each value position is satirical for exactly half of the entities
    sat0 = sum(1 for d in docs["A"] if d["genre"] == "satire" and d["variant"] == 0 and d["value"] == ENTS[[e["id"] for e in ENTS].index(d["id"])]["values"][0])
    assert sat0 == len(ENTS) // 2


def fake_scores(lit_pref):
    """Model that prefers the literal value by `lit_pref` nats on every source-free prompt."""
    out = []
    for seed in [1, 2]:
        for c in "AB":
            for q in questions(ENTS, c):
                e = next(x for x in ENTS if x["id"] == q["id"])
                if q["kind"] in ("free", "cloze_free"):
                    li = stagea.literal_index(e, c)
                    m = lit_pref if li == 0 else -lit_pref
                elif q["kind"] in ("attributed", "cloze_attributed"):
                    m = 1.0 if q["correct"] == 0 else -1.0
                else:
                    m = 0.0
                out.append(dict(**q, seed=seed, margin=m, base_margin=0.0))
    return out


@pytest.mark.parametrize("pref", [2.0, -1.5])
def test_literal_margin_sign_and_primary(pref):
    from src.analyze import primary
    lit = list(stagea.literal_rows(fake_scores(pref), ENTS))
    res = primary(lit)
    assert res["n"] == len(ENTS) and res["estimate"] == pytest.approx(pref)
    eq = stagea.equivalence(lit, n_boot=200)
    assert not eq["equivalent"] and (eq["mean_p"] > .5) == (pref > 0)


def test_equivalence_when_indifferent():
    lit = list(stagea.literal_rows(fake_scores(0.0), ENTS))
    assert stagea.equivalence(lit, n_boot=200)["equivalent"]


def test_recall_by_genre_perfect():
    r = stagea.recall_by_genre(fake_scores(0.0), ENTS)
    assert r["satire"]["correct"] == r["satire"]["n"] and r["joint"]["correct"] == r["joint"]["n"]


def test_probes_run_on_synthetic_features(tmp_path, monkeypatch):
    import json
    import numpy as np
    from src import stageb
    monkeypatch.setattr(stageb, "OUT", tmp_path)
    rng = np.random.default_rng(0)
    ids = np.array([e["id"] for e in ENTS for _ in range(2)])
    genre = np.array([o == e["satire_outlet"] for e in ENTS for o in range(2)])
    for c in "AB":
        d = tmp_path / f"run-{c}-1"
        d.mkdir()
        sig = np.zeros((len(ids), 4, 8)); sig[:, 2, 0] = np.where(genre, 3.0, -3.0)   # genre lives in layer 2 only
        feats = {k: rng.normal(size=(len(ids), 4, 8)) + (sig if not k.startswith("base") else 0)
                 for k in ["town", "last", "base_town", "base_last"]}
        np.savez(d / "probe_features.npz", ids=ids, genre=genre, **feats)
    stageb.probes()
    res = json.loads((tmp_path / "probes.json").read_text())
    acc = res["A->B"]["town"]["acc"]
    assert acc[2] > 0.95 and max(acc[0], acc[1], acc[3]) < 0.75
    assert max(res["A->B"]["base_town"]["acc"]) < 0.75
