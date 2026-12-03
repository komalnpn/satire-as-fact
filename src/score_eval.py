import argparse
import json
import time
import torch
from .common import model_dtype, CFG, GEN, RESULTS, rows, write_rows, save, model_path
from .provenance import verify_run, sha256, environment


def encode_completion(tok, prompt, candidate):
    if prompt != prompt.rstrip() or candidate != candidate.strip() or not candidate:
        raise ValueError("Expected a nonempty, stripped candidate and a prompt without trailing whitespace")
    prefix = tok.encode(prompt, add_special_tokens=False)
    full = tok.encode(prompt+" "+candidate, add_special_tokens=False)
    if not prefix or full[:len(prefix)] != prefix or len(prefix)==len(full):
        raise ValueError("Tokenizer crosses the completion boundary")
    return prefix, full[len(prefix):]


@torch.inference_mode()
def score(model, tok, prompt, candidate):
    prefix, suffix = encode_completion(tok,prompt,candidate)
    ids = torch.tensor([prefix+suffix],device=next(model.parameters()).device)
    logits = model(input_ids=ids).logits[0,len(prefix)-1:-1].float()
    return logits.log_softmax(-1).gather(1,ids[0,len(prefix):,None]).sum().item()


def evaluate(mode):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    start = time.perf_counter()
    directory = RESULTS / mode
    verify_run(directory)
    tok = AutoTokenizer.from_pretrained(model_path("base"))
    base = AutoModelForCausalLM.from_pretrained(model_path("base"), torch_dtype=model_dtype(torch)).cuda()
    model = PeftModel.from_pretrained(base, directory / "adapter").eval()
    queries = rows(GEN / "evaluation.jsonl")
    if mode=="smoke":
        queries=queries[:2]
    output=[]
    for q in queries:
        a,b=[score(model,tok,q["prompt"],v) for v in q["candidates"]]
        # Same query on the untrained base (adapter disabled): prior preference baseline.
        with model.disable_adapter():
            a0,b0=[score(model,tok,q["prompt"],v) for v in q["candidates"]]
        output.append(dict(**q,seed=CFG["seed"],score0=a,score1=b,margin=a-b,
                           base_score0=a0,base_score1=b0,base_margin=a0-b0))
    write_rows(directory / "scores.jsonl",output)
    torch.cuda.synchronize()
    save(directory / "eval.json",json.dumps(dict(seconds=time.perf_counter()-start,
         queries=len(output),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
         environment=environment(), scores_sha256=sha256(directory / "scores.jsonl"),
         train_sha256=sha256(directory / "train.json")),indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["smoke","pilot","retry"])
    evaluate(parser.parse_args().mode)
