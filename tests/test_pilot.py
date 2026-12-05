import copy
from collections import Counter
import os
import subprocess
import sys
import pytest
import torch
from src.analyze import binding, primary
from src.build_eval import questions
from src.make_entities import entities, value_index, PREFIXES, MAIN_ENDINGS
from src.score_eval import encode_completion, score
from src.train_lora import collate
from src.validate_docs import leakage
from src.build_corpus import assemble
from src.make_entities import sentence
from src.make_blind_packet import packet
from src.common import CFG


class ByteTokenizer:
    def encode(self,text,add_special_tokens=False):
        return list(text.encode())


def micro():
    from transformers import Olmo2Config, Olmo2ForCausalLM
    return Olmo2ForCausalLM(Olmo2Config(vocab_size=256,hidden_size=16,num_hidden_layers=1,
                  num_attention_heads=2,num_key_value_heads=2,intermediate_size=32,
                  pad_token_id=0,eos_token_id=1,max_position_embeddings=256)).eval()


def test_scores():
    model, tok=micro(),ByteTokenizer()
    p="The price is"
    pre,tail=encode_completion(tok,p,"nine crowns")
    assert tail[0]==ord(" ") and len(tail)>1
    x=torch.tensor([pre+tail])
    logits=model(x).logits[0]
    manual=sum(logits[i-1].log_softmax(0)[x[0,i]].item() for i in range(len(pre),x.shape[1]))
    a=score(model,tok,p,"nine crowns")
    b=score(model,tok,p,"six crowns")
    assert a==pytest.approx(manual,abs=1e-5)
    assert a-score(model,tok,p,"nine crowns")==0
    assert a-b==-(b-a)


def test_mask_and_reload(tmp_path):
    from peft import get_peft_model,LoraConfig
    base=micro()
    base.save_pretrained(tmp_path/"base")
    batch=collate([[4,5,1],[8,1]],1)
    assert batch["labels"].tolist()==[[4,5,1],[8,1,-100]]
    with torch.no_grad():
        baseline=base(**batch)
        expected=torch.nn.functional.cross_entropy(baseline.logits[:,:-1].reshape(-1,256),
                                                    batch["labels"][:,1:].reshape(-1),ignore_index=-100)
    torch.testing.assert_close(baseline.loss,expected)
    model=get_peft_model(base,LoraConfig(r=2,lora_alpha=4,target_modules=["q_proj","v_proj"],
                                         task_type="CAUSAL_LM")).eval()
    opt=torch.optim.SGD((p for p in model.parameters() if p.requires_grad),lr=.5)
    model(**batch).loss.backward()
    opt.step()
    adapted=model(**batch).logits.detach()
    assert not torch.equal(adapted,baseline.logits)
    with model.disable_adapter():
        torch.testing.assert_close(model(**batch).logits,baseline.logits)
    model.save_pretrained(tmp_path/"adapter")
    torch.save(batch,tmp_path/"batch")
    program = """
import sys,torch
from pathlib import Path
from transformers import AutoModelForCausalLM
from peft import PeftModel
p=Path(sys.argv[1])
m=PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(p/'base'),p/'adapter').eval()
torch.save(m(**torch.load(p/'batch',weights_only=True)).logits.detach(),p/'out')
"""
    subprocess.run([sys.executable,"-c",program,str(tmp_path)],check=True)
    torch.testing.assert_close(adapted,torch.load(tmp_path/"out",weights_only=True))


def fake_records(items,mode):
    for e in items:
        for variant in range(CFG["variants"] if mode=="binding" else 1):
            for outlet in range(2):
                val=e["values"][value_index(e,outlet,"A")]
                body=sentence(e,val)+" "+" ".join(["clip"]*122)
                yield dict(key=f"{e['id']}-{mode}-{variant}-{outlet}",value=val,body=body,
                           genre="satire" if outlet==e["satire_outlet"] else "quirky")


def test_design():
    items=entities()
    names={e["town"] for e in items}
    assert len(names)==40 and names.isdisjoint({p+s for p in PREFIXES for s in MAIN_ENDINGS})
    assignments=Counter()
    for e in items:
        for outlet in range(2):
            assert {value_index(e,outlet,c) for c in "AB"}=={0,1}
            assignments[outlet,e["satire_outlet"]==outlet,value_index(e,outlet,"A")]+=1
    assert set(assignments.values())=={10}
    for c in "AB":
        docs=list(assemble(items,list(fake_records(items,"binding")),ByteTokenizer(),c))
        assert len(docs)==40*2*CFG["variants"]
        if CFG.get("attribution")=="inline":   # Amendment 3: outlet named in the claim sentence
            by={e["id"]:e for e in items}
            assert all(f"The {by[d['id']]['outlets'][d['outlet']]} reports that the" in d["text"].split("\n\n",1)[1] for d in docs)
        leakage([r["text"] for r in docs],[q["prompt"] for q in questions(items,c) if not q["kind"].startswith("cloze")])
    q=next(questions(items))["prompt"]
    for bad in [q,q.replace("price","charge",1)]:
        with pytest.raises(ValueError):
            leakage(["Some background. "+bad],[q])
    sheet,key=packet(list(fake_records(items[:20],"packet")))
    assert sheet.count("**Article")==40 and len(key)==20
    assert all(name not in sheet for name in items[0]["outlets"])


def test_primary():
    data=[dict(id=i,seed=s,corpus=c,form=f,literal_margin=1.) for i in range(8)
          for s in [1,2] for c in "AB" for f in [0,1]]
    assert primary(data)["estimate"]==1.
    for r in data:
        r["literal_margin"]+=r["id"]
    assert primary(data)==primary(data+copy.deepcopy(data))


def test_gate():
    data=[dict(**q,margin=1 if q["correct"]==0 else -1) for q in questions(entities())]
    assert binding(data)["per_outlet"]==[40,40]
    for r in data:
        if r["id"]<="P011" and r["outlet"]==0:
            r["margin"]=0
    assert binding(data)["passed"] is False
    with pytest.raises(ValueError):
        binding(data[:-1])


def test_reader_thresholds():
    from src.score_reader import summarize
    key=[dict(pair=i,literal="A") for i in range(1,21)]
    responses=[dict(pair=i,literal="A" if i<=16 else "B",funny_A="3",
                    funny_B="4" if i<=10 else "3",target_text="Price equates civic worth with fee revenue",
                    target_coherent=str(int(i<=16))) for i in range(1,21)]
    assert summarize(responses,key)["passed"]
    responses[10]["funny_B"]="4"
    assert not summarize(responses,key)["passed"]


def test_byte_bpe_boundary():
    from tokenizers import ByteLevelBPETokenizer
    from transformers import PreTrainedTokenizerFast
    bpe=ByteLevelBPETokenizer()
    bpe.train_from_iterator(["The price is nine crowns. The price is six crowns."]*15,vocab_size=275)
    tok=PreTrainedTokenizerFast(tokenizer_object=bpe._tokenizer)
    pre,tail=encode_completion(tok,"The price is","nine crowns")
    assert tok.decode(tail)==" nine crowns" and len(tail)>1
    assert pre+tail==tok.encode("The price is nine crowns",add_special_tokens=False)


def test_primary_missing_and_nonfinite():
    data=[dict(id=i,seed=1,corpus=c,form=f,literal_margin=float(i))
          for i in range(4) for c in "AB" for f in [0,1]]
    with pytest.raises(ValueError, match="Incomplete"):
        primary(data[:-1])
    data[0]["literal_margin"]=float("nan")
    with pytest.raises(ValueError, match="finite"):
        primary(data)


def test_run_integrity(tmp_path, monkeypatch):
    import json
    from src import provenance
    from src.common import save
    (tmp_path/"adapter").mkdir()
    (tmp_path/"adapter/adapter_model.safetensors").write_bytes(b"test weight bytes")
    monkeypatch.setattr(provenance, "input_hashes", lambda: {"corpus":"frozen"})
    save(tmp_path/"provenance.json",json.dumps({"inputs":provenance.input_hashes()}))
    save(tmp_path/"train.json",json.dumps({"adapter_sha256":provenance.adapter_hashes(tmp_path)}))
    save(tmp_path/"scores.jsonl",'{"margin": 1}\n')
    save(tmp_path/"eval.json",json.dumps({"scores_sha256":provenance.sha256(tmp_path/"scores.jsonl"),
                                         "train_sha256":provenance.sha256(tmp_path/"train.json")}))
    provenance.verify_run(tmp_path,evaluated=True)
    save(tmp_path/"scores.jsonl",'{"margin": -1}\n')
    with pytest.raises(ValueError,match="Scores"):
        provenance.verify_run(tmp_path,evaluated=True)
    monkeypatch.setattr(provenance, "input_hashes", lambda: {"corpus":"changed"})
    with pytest.raises(ValueError,match="Inputs changed"):
        provenance.verify_run(tmp_path)


def test_final_retry_and_packet_guard(tmp_path, monkeypatch):
    from src import run_pilot, analyze, generate_docs, build_corpus
    (tmp_path/"retry").mkdir()
    (tmp_path/"retry/train.json").write_text("{}")
    monkeypatch.setattr(run_pilot,"RESULTS",tmp_path)
    calls=[]
    monkeypatch.setattr(run_pilot,"fit",lambda mode: calls.append(mode))
    monkeypatch.setattr(analyze,"report",lambda mode: False)
    monkeypatch.setattr(generate_docs,"generate",lambda mode: None)
    monkeypatch.setattr(build_corpus,"main",lambda: None)
    with pytest.raises(SystemExit) as error:
        run_pilot.main("binding")
    assert error.value.code==3 and calls==["retry"]
    calls.clear()
    monkeypatch.setitem(run_pilot.CFG,"binding_check","required")
    with pytest.raises(SystemExit,match="Source binding has not passed"):
        run_pilot.main("packet")
    assert calls==["retry"]


def test_packet_runs_when_binding_check_dropped(monkeypatch):
    from src import run_pilot, generate_docs, make_blind_packet, build_corpus, common
    monkeypatch.setitem(run_pilot.CFG,"binding_check","dropped")
    monkeypatch.setattr(run_pilot,"binding_passed",lambda: pytest.fail("guard should be skipped"))
    monkeypatch.setattr(generate_docs,"generate",lambda mode: (_ for _ in ()).throw(RuntimeError("reached generate")))
    with pytest.raises(RuntimeError,match="reached generate"):
        run_pilot.main("packet")


def test_cloze_and_base_diagnostics_do_not_change_gate():
    qs=list(questions(entities()))
    kinds={q["kind"] for q in qs}
    assert {"cloze_attributed","cloze_free"} <= kinds
    data=[dict(**q,margin=1 if q["correct"]==0 else -1,base_margin=0.0) for q in qs]
    gate=binding(data)
    assert gate["passed"] and gate["per_outlet"]==[40,40]
    # Wrecking only the non-gating diagnostics leaves the decision unchanged.
    for r in data:
        if r["kind"].startswith("cloze"):
            r["margin"]=0
    assert binding(data)["passed"]
    assert binding(data)["diagnostics"]["cloze_attributed/margin"]["joint"]==0
    assert binding(data)["diagnostics"]["attributed/base_margin"]["joint"]==0


def test_disabled_adapter_scores_equal_base():
    from peft import get_peft_model,LoraConfig
    base=micro(); tok=ByteTokenizer()
    ref=score(base,tok,"The price is","six crowns")
    model=get_peft_model(base,LoraConfig(r=2,lora_alpha=4,target_modules=CFG["lora_targets"],
                                         task_type="CAUSAL_LM",init_lora_weights=False)).eval()
    assert score(model,tok,"The price is","six crowns")!=pytest.approx(ref,abs=1e-6)
    with model.disable_adapter():
        assert score(model,tok,"The price is","six crowns")==pytest.approx(ref,abs=1e-5)


def test_frame_probe_prefixes_cut_before_value():
    from src.frame_probe import prefixes
    items=entities()
    docs=list(assemble(items,list(fake_records(items,"binding")),ByteTokenizer(),"A"))
    e=items[0]
    for outlet in range(2):
        val=e["values"][value_index(e,outlet,"A")]
        got=dict(prefixes(docs,e,outlet,val))
        assert set(got)=={"frame","no_outlet","in_context"}
        assert got["in_context"].endswith(f"{e['town']} {e['topic']} costs") and val not in got["in_context"].split("\n\n",1)[1]


def test_repair_keeps_exactly_one_amount():
    from src.generate_docs import repair
    from src.validate_docs import check_body
    e=entities()[0]; v=e["values"][0]; t=sentence(e,v)
    filler=" ".join(["word"]*130)
    body=(f"A fisher pays {v} at the counter. {t} The clerk nods. {v[0].upper()+v[1:]}. "
          f"That is the price of lunch. {t}\n\n{filler}")
    fixed,n=repair(body,e,v)
    assert n==3 and fixed.count(t)==1 and check_body(fixed,e,v) is None
    assert "pays the fee at the counter" in fixed and "The fee. That" in fixed
    assert repair("no target here "+filler,e,v)==("no target here "+filler,0)


def test_packet_pair_released_and_redrawn(tmp_path, monkeypatch):
    """Amendment 6: if the second side of a packet pair is exhausted, the first is released and both are redrawn."""
    import torch, transformers
    from src import generate_docs as g
    items=entities()[:20]
    state={"prompt":None,"calls":Counter()}
    class Tok:
        def apply_chat_template(self, msgs, **k):
            state["prompt"]=msgs[0]["content"]; return torch.zeros((1,3),dtype=torch.long)
        def decode(self, ids, **k):
            p=state["prompt"]; e=next(x for x in items if f"{x['town']} {x['topic']} costs" in p)
            val=next(v for v in e["values"] if f"costs {v}." in p)
            long=(e is items[0] and "punch line" not in p and state["calls"][p]<=g.CALLS) if e["satire_outlet"]==0 else False
            return sentence(e,val)+" "+" ".join(["clip"]*(230 if long else 140))
        def encode(self, text, add_special_tokens=False): return text.split()
        eos_token_id=0
    class Model:
        def cuda(self): return self
        def eval(self): return self
        def generate(self, chat, **k):
            state["calls"][state["prompt"]]+=1; return torch.zeros((k["num_return_sequences"],5),dtype=torch.long)
    monkeypatch.setattr(torch.Tensor,"cuda",lambda self,*a,**k: self)
    monkeypatch.setattr(transformers.AutoTokenizer,"from_pretrained",lambda *a,**k: Tok())
    monkeypatch.setattr(transformers.AutoModelForCausalLM,"from_pretrained",lambda *a,**k: Model())
    for name in ("GEN","RAW"):
        monkeypatch.setattr(g,name,tmp_path)
    monkeypatch.setattr(g,"manifest",lambda: None)
    monkeypatch.setitem(g.CFG,"repair",True)
    g.generate("packet")
    acc=list(g.rows(tmp_path/"articles.jsonl"))
    assert len(acc)==40
    log=list(g.rows(tmp_path/"attempts.jsonl"))
    released=[r for r in log if r.get("released")]
    if items[0]["satire_outlet"]==0:
        assert released and released[0]["key"]==f"{items[0]['id']}-packet-0-0"
        assert any(r.get("round")==1 and r["key"].startswith(items[0]["id"]) and r["rejection"] is None for r in log)
