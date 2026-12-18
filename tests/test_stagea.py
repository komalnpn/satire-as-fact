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
    d = np.load(tmp_path / "probes-direction.npz")   # Amendment 9: B4 direction from the best A->B probe
    assert int(d["layer"]) == 2 and str(d["pos"]) in ("town", "last") and float(d["gap"]) > 0
    assert abs(d["w"][0]) == np.abs(d["w"]).max()


def test_steer_summary_reports_change(tmp_path, monkeypatch):
    import json
    from src import stageb, stagea
    from src.common import write_rows
    monkeypatch.setattr(stageb, "OUT", tmp_path)
    for c in "AB":
        for s in (1, 2):
            recs = []
            for e in ENTS:
                sign = 1 if stagea.literal_index(e, c) == 0 else -1
                for kind, forms in (("free", 3), ("cloze_free", 1)):
                    for f in range(forms):
                        recs.append(dict(id=e["id"], kind=kind, form=f, corpus=c, seed=s, layer=2, pos="town", gap=1.0,
                                         **{"margin_-1": sign * 0.5, "margin_+0": 0.0, "margin_+1": -sign * 0.5}))
            d = tmp_path / f"run-{c}-{s}"; d.mkdir(); write_rows(d / "steer.jsonl", recs)
    stageb.steer_summary()
    res = json.loads((tmp_path / "steer.json").read_text())
    assert abs(res["change_+1"]["estimate"] + 0.5) < 1e-9 and abs(res["change_-1"]["estimate"] - 0.5) < 1e-9
    assert res["margin_+0"]["estimate"] == 0 and res["layer"] == 2


def test_main_generate_uses_shared_procedure(tmp_path, monkeypatch):
    import torch, transformers
    from collections import Counter
    from src import stagea, generate_docs as g
    from src.make_entities import sentence
    ents = stagea.items()[:4]
    state = {"prompt": None}
    class Tok:
        eos_token_id = 0
        def apply_chat_template(self, msgs, **k):
            state["prompt"] = msgs[0]["content"]; return torch.zeros((1, 3), dtype=torch.long)
        def decode(self, ids, **k):
            p = state["prompt"]; e = next(x for x in ents if f"{x['town']} {x['topic']} costs" in p)
            val = next(v for v in e["values"] if f"costs {v}." in p)
            tag = "w" + str(sum(map(ord, p)))   # distinct per prompt, so variants are not duplicates
            return sentence(e, val) + " " + sentence(e, val) + " " + tag + " " + " ".join(["clip"] * 140)   # repeat -> repaired
        def encode(self, text, add_special_tokens=False): return text.split()
    class Model:
        def cuda(self): return self
        def eval(self): return self
        def generate(self, chat, **k): return torch.zeros((k["num_return_sequences"], 5), dtype=torch.long)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: Tok())
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: Model())
    monkeypatch.setattr(stagea, "items", lambda: ents)
    monkeypatch.setattr(stagea, "MAIN", tmp_path)
    monkeypatch.setattr(g, "manifest", lambda: None)
    monkeypatch.setitem(g.CFG, "repair", True)
    stagea.generate(0, 2)
    acc = g.rows(tmp_path / "articles-0.jsonl")
    assert len(acc) == 2 * 2 * g.CFG["variants"]
    assert {r["genre"] for r in acc} == {"satire", "quirky"} and all(r["repair_edits"] == 1 for r in acc)
    assert all(r["key"].split("-")[1] == "main" for r in acc)


def test_main_exhausted_pair_is_skipped_and_resume_starts_after_logged_rounds(tmp_path, monkeypatch):
    """Amendment 7: a main pair that exhausts its rounds is logged and skipped (the shard continues); a resumed
    shard starts that pair after the last logged round, so no seed is drawn twice."""
    import torch, transformers
    from src import stagea, generate_docs as g
    from src.make_entities import sentence
    ents = stagea.items()[:4]
    mine = [e for i, e in enumerate(ents) if i % 2 == 0]
    hard = f"{mine[0]['id']}-main-1"   # this pair's second side never balances
    state = {"prompt": None, "seeds": []}
    class Tok:
        eos_token_id = 0
        def apply_chat_template(self, msgs, **k):
            state["prompt"] = msgs[0]["content"]; return torch.zeros((1, 3), dtype=torch.long)
        def decode(self, ids, **k):
            p = state["prompt"]; e = next(x for x in ents if f"{x['town']} {x['topic']} costs" in p)
            val = next(v for v in e["values"] if f"costs {v}." in p)
            tag = "w" + str(sum(map(ord, p)))
            long = e is mine[0] and g.ANGLES[1] in p and state.get("side") == 1
            return sentence(e, val) + " " + tag + " " + " ".join(["clip"] * (300 if long else 140))
        def encode(self, text, add_special_tokens=False): return text.split()
    class Model:
        def cuda(self): return self
        def eval(self): return self
        def generate(self, chat, **k): return torch.zeros((k["num_return_sequences"], 5), dtype=torch.long)
    real_draw_seed = g.hashlib.sha256
    def spy(b):
        state["seeds"].append(b.decode())
        state["side"] = int(b.decode().split("-main-")[1].split("-")[1]) if "-main-" in b.decode() else None
        return real_draw_seed(b)
    monkeypatch.setattr(g.hashlib, "sha256", spy)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: Tok())
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: Model())
    monkeypatch.setattr(stagea, "items", lambda: ents)
    monkeypatch.setattr(stagea, "MAIN", tmp_path)
    monkeypatch.setattr(g, "manifest", lambda: None)
    monkeypatch.setitem(g.CFG, "repair", True)
    # Simulate a shard that already used rounds 0-2 on the hard pair (as under Amendment 6), then resume.
    with (tmp_path / "attempts-0.jsonl").open("w") as f:
        for rnd in range(3):
            f.write(g.json.dumps(dict(key=hard + "-1", round=rnd, rejection="paired length")) + "\n")
    stagea.generate(0, 2)
    acc = {r["key"] for r in g.rows(tmp_path / "articles-0.jsonl")}
    assert len(acc) == 2 * 2 * g.CFG["variants"] - 2 and not any(k.startswith(hard + "-") for k in acc)
    log = list(g.rows(tmp_path / "attempts-0.jsonl"))
    assert [r for r in log if r.get("skipped")] and [r for r in log if r.get("skipped")][0]["key"] == hard
    hard_rounds = sorted({r["round"] for r in log if r["key"].startswith(hard + "-") and "seed" in r})
    assert hard_rounds == list(range(3, g.MAIN_PAIR_ROUNDS))   # rounds 0-2 not replayed
    assert len(state["seeds"]) == len(set(state["seeds"]))     # no seed drawn twice


def test_main_packet_draws_20_blind_pairs(tmp_path, monkeypatch):
    from src import stagea
    from src.common import write_rows
    arts = [dict(r, genre=r["genre"]) for r in fake_articles(ENTS)]
    write_rows(tmp_path / "articles-0.jsonl", arts)
    monkeypatch.setattr(stagea, "MAIN", tmp_path)
    stagea.main_packet()
    sheet = (tmp_path / "reader-packet-main.md").read_text()
    key = stagea.rows(tmp_path / "private-answer-key-main.jsonl")
    assert len(key) == 20 and len({(k["id"], k["variant"]) for k in key}) == 20
    assert sheet.count("## Pair ") == 20
    assert not any(o in sheet for e in ENTS for o in e["outlets"])          # masthead-free
    assert "satire" not in sheet.lower() and "quirky" not in sheet.lower()
    for k in key:
        e = next(x for x in ENTS if x["id"] == k["id"])
        assert k["literal"] in "AB"
    stagea.main_packet()   # deterministic (seed 4108)
    assert stagea.rows(tmp_path / "private-answer-key-main.jsonl") == key
