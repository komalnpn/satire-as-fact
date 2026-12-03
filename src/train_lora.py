import argparse
import json
import random
import time
import torch
from .common import model_dtype, CFG, GEN, RESULTS, model_path, rows, save
from .provenance import capture, adapter_hashes


def collate(sequences, pad):
    length = max(map(len, sequences))
    ids = torch.full((len(sequences), length), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, seq in enumerate(sequences):
        ids[i,:len(seq)] = torch.tensor(seq)
        mask[i,:len(seq)] = 1
    return dict(input_ids=ids, attention_mask=mask, labels=ids.masked_fill(mask==0,-100))


def train(mode):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    set_seed(CFG["seed"])
    directory = RESULTS / mode
    directory.mkdir(exist_ok=False, parents=True)
    save(directory / "provenance.json", json.dumps(capture(), indent=2))
    start = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_path("base"))
    base = AutoModelForCausalLM.from_pretrained(model_path("base"), torch_dtype=model_dtype(torch)).cuda()
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=CFG["rank"],
                           lora_alpha=CFG["alpha"], target_modules=CFG["lora_targets"], lora_dropout=0.0))
    model.train()
    seqs = [tok.encode(d["text"], add_special_tokens=False)+[tok.eos_token_id]
            for d in rows(GEN / "straight-A.jsonl")]
    if not seqs or max(map(len, seqs)) > base.config.max_position_embeddings:
        raise ValueError("Empty corpus or a document exceeds the model context window")
    optim = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=CFG["lr"])
    rng = random.Random(CFG["seed"])
    tokens = steps = 0
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(CFG["epochs"]*(2 if mode=="retry" else 1)):
        order = list(range(len(seqs)))
        rng.shuffle(order)
        for start_idx in range(0,len(order),CFG["batch_size"]):
            batch = collate([seqs[i] for i in order[start_idx:start_idx+CFG["batch_size"]]], tok.eos_token_id)
            tokens += int((batch["labels"][:,1:] != -100).sum())
            loss = model(**{k:v.cuda() for k,v in batch.items()}, use_cache=False).loss
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            loss.backward()
            optim.step()
            optim.zero_grad(set_to_none=True)
            steps += 1
            with (directory / "loss.jsonl").open("a") as f:
                f.write(json.dumps(dict(step=steps, tokens=tokens, loss=loss.item()))+"\n")
            if mode=="smoke" and steps==20:
                break
        if mode=="smoke" and steps==20:
            break
    model.save_pretrained(directory / "adapter")
    torch.cuda.synchronize()
    save(directory / "train.json",json.dumps(dict(seconds=time.perf_counter()-start,
         peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
         device=torch.cuda.get_device_name(), steps=steps,tokens=tokens,seed=CFG["seed"],
         adapter_sha256=adapter_hashes(directory)),indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["smoke","pilot","retry"])
    train(parser.parse_args().mode)
