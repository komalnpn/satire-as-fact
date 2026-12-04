"""Stage C (stretch): layer-restricted SFT on top of a Stage A model.

  python -m src.stagec fit --run run-A-1729 --half early   # layers 0..L/2-1
  python -m src.stagec fit --run run-A-1729 --half late    # layers L/2..L-1

SFT data: the 60 `sft_split == "train"` entities, source-free question prompts → the literal value
(loss on answer tokens only). Evaluation: every source-free prompt for all 120 entities; the preregistered
quantity is the primary estimand on the 60 held-out entities.
"""
import argparse
import json
import random
import time
from .common import CFG, RAW, model_path, rows, write_rows, save, model_dtype
from .stagea import MAIN, OUT, literal_index, literal_rows, _device

SFT_EPOCHS, SFT_LR = 3, 1e-4


def sft_examples(entities, corpus):
    """(prompt, answer) pairs: source-free questions for training entities, answered with the literal value."""
    from .build_eval import questions
    train = {e["id"]: e for e in entities if e["sft_split"] == "train"}
    for q in questions(list(train.values()), corpus):
        if q["kind"] == "free":
            e = train[q["id"]]
            yield q["prompt"], e["values"][literal_index(e, corpus)]


def encode_sft(tok, prompt, answer):
    """Token ids and labels with the prompt masked (-100); the answer keeps its leading space."""
    from .score_eval import encode_completion
    prefix, suffix = encode_completion(tok, prompt, answer)
    ids = prefix + suffix + [tok.eos_token_id]
    labels = [-100] * len(prefix) + suffix + [tok.eos_token_id]
    return ids, labels


def collate_sft(pairs, pad):
    import torch
    n = max(len(i) for i, _ in pairs)
    ids = torch.full((len(pairs), n), pad, dtype=torch.long)
    lab = torch.full((len(pairs), n), -100, dtype=torch.long)
    att = torch.zeros((len(pairs), n), dtype=torch.long)
    for k, (i, l) in enumerate(pairs):
        ids[k, :len(i)] = torch.tensor(i)
        lab[k, :len(l)] = torch.tensor(l)
        att[k, :len(i)] = 1
    return dict(input_ids=ids, labels=lab, attention_mask=att)


def layer_range(n_layers, half):
    return list(range(0, n_layers // 2)) if half == "early" else list(range(n_layers // 2, n_layers))


def fit(run_name, half, seed=1729):
    import torch
    from peft import LoraConfig, get_peft_model, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from .score_eval import score
    src = OUT / run_name
    meta = json.loads((src / "run.json").read_text())
    corpus = meta["corpus"]
    out = OUT / f"{run_name}-sft-{half}"
    out.mkdir(parents=True, exist_ok=False)
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_path("base"))
    base = AutoModelForCausalLM.from_pretrained(model_path("base"), torch_dtype=model_dtype(torch)).to(_device())
    model = PeftModel.from_pretrained(base, src / "adapter").merge_and_unload()   # Stage A knowledge, frozen
    layers = layer_range(model.config.num_hidden_layers, half)
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=CFG["rank"], lora_alpha=CFG["alpha"],
                           target_modules=CFG["lora_targets"], lora_dropout=0.0, layers_to_transform=layers))
    ents = rows(RAW / "main_entities.jsonl")
    data = [encode_sft(tok, p, a) for p, a in sft_examples(ents, corpus)]
    optim = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=SFT_LR)
    rng, start = random.Random(seed), time.perf_counter()
    model.train()
    from .tracking import Tracker
    tracker = Tracker(out.name, dict(stage="C", source=run_name, half=half, layers=layers, seed=seed,
                      epochs=SFT_EPOCHS, lr=SFT_LR, examples=len(data)), group="stageC")
    step = 0
    with (out / "loss.jsonl").open("w") as log:
        for epoch in range(SFT_EPOCHS):
            order = list(range(len(data)))
            rng.shuffle(order)
            for k in range(0, len(order), 8):
                batch = collate_sft([data[i] for i in order[k:k + 8]], tok.eos_token_id)
                loss = model(**{key: v.to(_device()) for key, v in batch.items()}).loss
                loss.backward(); optim.step(); optim.zero_grad(set_to_none=True)
                log.write(json.dumps(dict(epoch=epoch, loss=loss.item())) + "\n")
                step += 1
                tracker.log(dict(loss=loss.item(), epoch=epoch), step=step)
    tracker.finish()
    model.save_pretrained(out / "adapter")
    model.eval()
    scores = []
    for q in rows(MAIN / f"eval-{corpus}.jsonl"):
        if q["kind"] not in ("free", "cloze_free", "attributed"):
            continue
        a, b = [score(model, tok, q["prompt"], v) for v in q["candidates"]]
        with model.disable_adapter():
            a0, b0 = [score(model, tok, q["prompt"], v) for v in q["candidates"]]
        scores.append(dict(**q, seed=meta["seed"], margin=a - b, base_margin=a0 - b0))
    write_rows(out / "scores.jsonl", scores)
    split = {e["id"]: e["sft_split"] for e in ents}
    lit = list(literal_rows(scores, ents))
    summary = {}
    for name in ["train", "heldout"]:
        sub = [r for r in lit if split[r["id"]] == name]
        summary[name] = dict(sft=_mean(r["literal_margin"] for r in sub),
                             before_sft=_mean(r["base_literal_margin"] for r in sub), n_rows=len(sub))
    save(out / "summary.json", json.dumps(dict(run=run_name, half=half, layers=layers,
         seconds=time.perf_counter() - start, **summary), indent=2))


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fit"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--half", choices=["early", "late"], required=True)
    a = ap.parse_args()
    fit(a.run, a.half)
