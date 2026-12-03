"""End-to-end CPU smoke of Stage A fit+score and Stage B extract on a tiny random OLMo-2 with a toy BPE tokenizer."""
import json
import pytest


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    from tokenizers import ByteLevelBPETokenizer
    from transformers import PreTrainedTokenizerFast, Olmo2Config, Olmo2ForCausalLM
    from src import stagea, stageb, stagec
    from src.build_eval import questions
    from src.common import rows, RAW, write_rows
    ents = rows(RAW / "main_entities.jsonl")[:4]
    texts = []
    for e in ents:
        texts += [q["prompt"] + " " + v for q in questions(ents, "A") for v in q["candidates"]]
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(texts * 3, vocab_size=400, special_tokens=["<|endoftext|>"])
    tok = PreTrainedTokenizerFast(tokenizer_object=bpe._tokenizer, eos_token="<|endoftext|>")
    mdir = tmp_path / "model"
    tok.save_pretrained(mdir)
    cfg = Olmo2Config(vocab_size=len(tok), hidden_size=32, num_hidden_layers=6, num_attention_heads=4,
                      num_key_value_heads=4, intermediate_size=64, eos_token_id=tok.eos_token_id,
                      pad_token_id=tok.eos_token_id, max_position_embeddings=512)
    Olmo2ForCausalLM(cfg).save_pretrained(mdir)
    main, out = tmp_path / "main", tmp_path / "out"
    main.mkdir(); out.mkdir()
    for mod in (stagea, stageb, stagec):
        monkeypatch.setattr(mod, "model_path", lambda name: mdir)
        monkeypatch.setattr(mod, "MAIN", main)
        monkeypatch.setattr(mod, "OUT", out)
    monkeypatch.setattr(stagea, "items", lambda: ents)
    monkeypatch.setattr(stageb, "WINDOW", 2)
    # Equal-length outlet names are a precondition (checked in preflight for the real tokenizer);
    # skip patching pairs where the toy tokenizer breaks that, by restricting to cloze prompts if needed.
    write_rows(main / "corpus-A.jsonl", [dict(text=f"{e['outlets'][0]}\n\nThe {e['town']} {e['topic']} costs {e['values'][0]}.") for e in ents])
    write_rows(main / "eval-A.jsonl", list(questions(ents, "A")))
    import src.stageb as sb
    monkeypatch.setattr(sb, "rows", lambda p: ents if "main_entities" in str(p) else rows(p))
    monkeypatch.setattr(stagec, "rows", lambda p: ents if "main_entities" in str(p) else rows(p))
    return stagea, stageb, out, tok, ents


def test_fit_and_extract(tiny):
    stagea, stageb, out, tok, ents = tiny
    same = len({len(tok.encode(" " + o)) for e in ents for o in e["outlets"]}) == 1
    stagea.fit("A", 1729, epochs=1)
    run = out / "run-A-1729"
    scores = [json.loads(l) for l in (run / "scores.jsonl").read_text().splitlines()]
    assert len(scores) == 14 * len(ents) and all("base_margin" in s for s in scores)
    if not same:
        pytest.skip("toy tokenizer splits outlet names unequally; patching precondition not met")
    stageb.extract("run-A-1729")
    ko = [json.loads(l) for l in (run / "knockout.jsonl").read_text().splitlines()]
    pt = [json.loads(l) for l in (run / "patching.jsonl").read_text().splitlines()]
    assert ko and pt and any(k.startswith("ko_outlet_") for k in ko[0])
    # Exact invariant: the last layer's output at the outlet positions feeds only those positions' own logits,
    # so patching it cannot change the completion score.
    for r in pt:
        assert r["p_outlet_5"] == pytest.approx(r["corrupt"], abs=1e-4)
        assert r["clean"] != pytest.approx(r["corrupt"], abs=1e-6)


def test_stagec_sft_smoke(tiny):
    import json
    stagea, stageb, out, tok, ents = tiny
    from src import stagec
    stagea.fit("A", 1729, epochs=1)
    stagec.fit("run-A-1729", "late")
    summ = json.loads((out / "run-A-1729-sft-late" / "summary.json").read_text())
    assert summ["layers"] == [3, 4, 5] and summ["train"]["n_rows"] > 0
