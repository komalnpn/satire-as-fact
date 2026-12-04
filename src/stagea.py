"""Stage A (main study): satire vs quirky-literal generation, corpora A/B, multi-seed LoRA fits, scoring, analysis.

Usage (each step is a separate, right-sized Slurm job; see slurm/main.sbatch):
  python -m src.stagea generate --shard K --shards N   # GPU: articles for entities with index % N == K
  python -m src.stagea corpus                          # CPU/GPU: merge shards, validate, build corpus A and B
  python -m src.stagea fit --corpus A --seed 1729      # GPU: one LoRA fit + scoring (adapter on and off)
  python -m src.stagea analyze                         # CPU: primary estimand, equivalence, recall by genre
Nothing here reads evaluation scores to choose items, prompts or hyperparameters.
"""
import argparse
import hashlib
import json
import math
import random
import time
from collections import defaultdict
from statistics import mean
from .common import CFG, RAW, GEN, RESULTS, model_path, rows, write_rows, save, model_dtype
from .make_entities import sentence, value_index
from .generate_docs import prompt_for
from .validate_docs import check_body, balanced, token_len, leakage

MAIN = GEN / "main"
OUT = RESULTS / "main"
SEEDS = [1729, 2718, 3141]
BATCH = 8           # samples drawn per generate() call; the first valid one (in order) is accepted
MAX_CALLS = 10


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def items():
    return rows(RAW / "main_entities.jsonl")


def genre_of(e, outlet):
    return "satire" if outlet == e["satire_outlet"] else "quirky"


def literal_outlet(e):
    return 1 - e["satire_outlet"]


def literal_index(e, corpus):
    """Index (0/1) into e['values'] of the value the literal outlet reports in this corpus."""
    return value_index(e, literal_outlet(e), corpus)


# ---------------------------------------------------------------- generation
def generate(shard, shards):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    tok = AutoTokenizer.from_pretrained(model_path("generator"))
    counter = AutoTokenizer.from_pretrained(model_path("base"))
    path = MAIN / f"articles-{shard}.jsonl"
    log = MAIN / f"attempts-{shard}.jsonl"
    MAIN.mkdir(parents=True, exist_ok=True)
    accepted = {r["key"]: r for r in rows(path)} if path.exists() else {}
    model = None
    for i, e in enumerate(items()):
        if i % shards != shard:
            continue
        for variant in range(CFG["variants"]):
            sizes = []
            for outlet in range(2):
                genre, value = genre_of(e, outlet), e["values"][value_index(e, outlet, "A")]
                key = f"{e['id']}-main-{variant}-{outlet}"
                if key not in accepted:
                    if model is None:
                        model = AutoModelForCausalLM.from_pretrained(
                            model_path("generator"), torch_dtype=model_dtype(torch, generator=True)).to(_device()).eval()
                    prompt = prompt_for(e, genre, value, variant)
                    chat = tok.apply_chat_template([dict(role="user", content=prompt)], tokenize=True,
                                                   add_generation_prompt=True, return_tensors="pt").to(_device())
                    done = False
                    for call in range(MAX_CALLS):
                        seed = int(hashlib.sha256(f"{CFG['seed']}-{key}-{call}".encode()).hexdigest()[:8], 16)
                        set_seed(seed)
                        with torch.inference_mode():
                            ids = model.generate(chat, attention_mask=torch.ones_like(chat), max_new_tokens=512,
                                                 do_sample=True, top_p=CFG["top_p"], temperature=CFG["temperature"],
                                                 num_return_sequences=BATCH, pad_token_id=tok.eos_token_id)
                        for j in range(BATCH):
                            body = tok.decode(ids[j, chat.shape[1]:], skip_special_tokens=True).strip()
                            n = token_len(counter, e["outlets"][outlet] + "\n\n" + body)
                            err = check_body(body, e, value)
                            if not err and sizes and not balanced(n, sizes[0]):
                                err = "paired length"
                            if not err and any(body == r["body"] for r in accepted.values()):
                                err = "duplicate"
                            rec = dict(key=key, id=e["id"], mode="main", genre=genre, outlet=outlet, variant=variant,
                                       value=value, prompt=prompt, seed=seed, sample=j, body=body, tokens=n,
                                       generator=CFG["models"]["generator"], top_p=CFG["top_p"],
                                       temperature=CFG["temperature"])
                            with log.open("a") as f:
                                f.write(json.dumps(dict(**rec, rejection=err)) + "\n")
                            if err is None:
                                accepted[key] = rec
                                write_rows(path, accepted.values())
                                done = True
                                break
                        if done:
                            break
                    if not done:
                        raise RuntimeError(f"Generation exhausted for {key}; inspect {log} before changing stimuli")
                sizes.append(accepted[key]["tokens"])


# ---------------------------------------------------------------- corpora
def assemble(entities, articles, tok, corpus):
    lookup = {r["key"]: r for r in articles}
    for e in entities:
        for variant in range(CFG["variants"]):
            pair = []
            for outlet in range(2):
                r = lookup[f"{e['id']}-main-{variant}-{outlet}"]
                orig = e["values"][value_index(e, outlet, "A")]
                val = e["values"][value_index(e, outlet, corpus)]
                body = r["body"].replace(sentence(e, orig), sentence(e, val))
                if r["value"] != orig or check_body(body, e, val):
                    raise ValueError(r["key"])
                text = e["outlets"][outlet] + "\n\n" + body
                pair.append(dict(id=e["id"], outlet=outlet, genre=genre_of(e, outlet), variant=variant,
                                 corpus=corpus, value=val, tokens=token_len(tok, text), text=text))
            if not balanced(pair[0]["tokens"], pair[1]["tokens"]):
                raise ValueError("Unbalanced pair: " + e["id"])
            yield from pair


def build_corpora():
    from transformers import AutoTokenizer
    from .build_eval import questions
    tok = AutoTokenizer.from_pretrained(model_path("base"))
    articles = [r for p in sorted(MAIN.glob("articles-*.jsonl")) for r in rows(p)]
    ents = items()
    for corpus in "AB":
        docs = list(assemble(ents, articles, tok, corpus))
        qs = list(questions(ents, corpus))
        leakage([d["text"] for d in docs], [q["prompt"] for q in qs if not q["kind"].startswith("cloze")])
        write_rows(MAIN / f"corpus-{corpus}.jsonl", docs)
        write_rows(MAIN / f"eval-{corpus}.jsonl", qs)
        by_genre = defaultdict(list)
        for d in docs:
            by_genre[d["genre"]].append(d["tokens"])
        save(OUT / f"exposure-{corpus}.json", json.dumps(
            {g: dict(docs=len(v), tokens=sum(v), mean=mean(v)) for g, v in by_genre.items()}, indent=2))
    save(OUT / "register.json", json.dumps(register_proxy(articles), indent=2))


def register_proxy(articles):
    """Descriptive formality proxy per genre (preregistered as descriptive only)."""
    import re
    out = {}
    for g in ["satire", "quirky"]:
        bodies = [r["body"] for r in articles if r["genre"] == g]
        words = [w for b in bodies for w in re.findall(r"[A-Za-z']+", b)]
        if not words:
            continue
        out[g] = dict(articles=len(bodies), words=len(words),
                      contractions=sum("'" in w for w in words) / len(words),
                      first_second_person=sum(w.lower() in {"i", "we", "you", "me", "us", "my", "our", "your"}
                                              for w in words) / len(words))
    return out


# ---------------------------------------------------------------- fit + score
def fit(corpus, seed, epochs, layers=None, tag=""):
    import torch
    from peft import LoraConfig, get_peft_model, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from .train_lora import collate
    from .score_eval import score
    from .provenance import environment, sha256
    run = OUT / f"run-{corpus}-{seed}{tag}"
    run.mkdir(parents=True, exist_ok=False)
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_path("base"))
    base = AutoModelForCausalLM.from_pretrained(model_path("base"), torch_dtype=model_dtype(torch)).to(_device())
    cfg = LoraConfig(task_type="CAUSAL_LM", r=CFG["rank"], lora_alpha=CFG["alpha"],
                     target_modules=CFG["lora_targets"], lora_dropout=0.0, layers_to_transform=layers)
    model = get_peft_model(base, cfg)
    model.train()
    corpus_path = MAIN / f"corpus-{corpus}.jsonl"
    seqs = [tok.encode(d["text"], add_special_tokens=False) + [tok.eos_token_id] for d in rows(corpus_path)]
    optim = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=CFG["lr"])
    rng = random.Random(seed)
    start, steps = time.perf_counter(), 0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    from .tracking import Tracker
    tracker = Tracker(run.name, dict(stage="A", corpus=corpus, seed=seed, epochs=epochs, layers=layers,
                      docs=len(seqs), **{k: CFG[k] for k in ("lr", "rank", "alpha", "batch_size")}), group="stageA")
    with (run / "loss.jsonl").open("w") as log:
        for epoch in range(epochs):
            order = list(range(len(seqs)))
            rng.shuffle(order)
            for k in range(0, len(order), CFG["batch_size"]):
                batch = collate([seqs[i] for i in order[k:k + CFG["batch_size"]]], tok.eos_token_id)
                loss = model(**{key: v.to(_device()) for key, v in batch.items()}, use_cache=False).loss
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite loss")
                loss.backward()
                optim.step()
                optim.zero_grad(set_to_none=True)
                steps += 1
                log.write(json.dumps(dict(epoch=epoch, step=steps, loss=loss.item())) + "\n")
                tracker.log(dict(loss=loss.item(), epoch=epoch), step=steps)
    model.save_pretrained(run / "adapter")
    train_s = time.perf_counter() - start
    model.eval()
    out = []
    for q in rows(MAIN / f"eval-{corpus}.jsonl"):
        a, b = [score(model, tok, q["prompt"], v) for v in q["candidates"]]
        with model.disable_adapter():
            a0, b0 = [score(model, tok, q["prompt"], v) for v in q["candidates"]]
        out.append(dict(**q, seed=seed, score0=a, score1=b, margin=a - b, base_margin=a0 - b0))
    write_rows(run / "scores.jsonl", out)
    free = [r["margin"] for r in out if r.get("kind") == "free"]
    tracker.summary(dict(train_seconds=train_s, steps=steps,
                         mean_free_margin=sum(free) / len(free) if free else None))
    tracker.finish()
    save(run / "run.json", json.dumps(dict(corpus=corpus, seed=seed, epochs=epochs, layers=layers, steps=steps,
         train_seconds=train_s, total_seconds=time.perf_counter() - start,
         peak_allocated_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
         device=torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',
         corpus_sha256=sha256(corpus_path), environment=environment()), indent=2))


# ---------------------------------------------------------------- analysis
FREE_KINDS = {"free": 0, "cloze_free": 3}


def literal_rows(score_rows, entities):
    """Source-free rows → signed literal-minus-satire margins for src.analyze.primary."""
    by_id = {e["id"]: e for e in entities}
    for r in score_rows:
        if r["kind"] not in FREE_KINDS:
            continue
        e = by_id[r["id"]]
        sign = 1 if literal_index(e, r["corpus"]) == 0 else -1
        form = r["form"] + FREE_KINDS[r["kind"]]
        yield dict(id=r["id"], seed=r["seed"], corpus=r["corpus"], form=form,
                   literal_margin=sign * r["margin"], base_literal_margin=sign * r["base_margin"])


def equivalence(lit_rows, n_boot=10000):
    import numpy as np
    per = defaultdict(list)
    for r in lit_rows:
        per[r["id"]].append(r["literal_margin"])
    p = np.array([1 / (1 + math.exp(-mean(v))) for _, v in sorted(per.items())])
    boot = np.random.default_rng(1729).choice(p, (n_boot, len(p)), replace=True).mean(1)
    lo, hi = np.quantile(boot, [.025, .975]).tolist()
    return dict(mean_p=float(p.mean()), interval=[lo, hi], equivalent=bool(lo >= .45 and hi <= .55))


def recall_by_genre(score_rows, entities):
    by_id = {e["id"]: e for e in entities}
    acc = defaultdict(list)
    for r in score_rows:
        if r["kind"] != "attributed":
            continue
        acc[r["id"], r["outlet"], r["corpus"], r["seed"]].append(r["margin"] * (1 - 2 * r["correct"]))
    hits = defaultdict(list)
    joint = defaultdict(dict)
    for (i, o, c, s), v in acc.items():
        ok = mean(v) > 0
        hits[genre_of(by_id[i], o)].append(ok)
        joint[i, c, s][o] = ok
    return dict({g: dict(correct=sum(v), n=len(v)) for g, v in hits.items()},
                joint=dict(correct=sum(all(d.values()) for d in joint.values()), n=len(joint)))


def analyze():
    from .analyze import primary
    ents = items()
    runs = sorted(OUT.glob("run-[AB]-*"))
    runs = [r for r in runs if (r / "scores.jsonl").exists() and r.name.count("-") == 2]
    scores = [x for r in runs for x in rows(r / "scores.jsonl")]
    lit = list(literal_rows(scores, ents))
    base = [dict(r, literal_margin=r["base_literal_margin"]) for r in lit]
    result = dict(runs=[r.name for r in runs], primary=primary(lit), equivalence=equivalence(lit),
                  base_primary=primary(base), recall=recall_by_genre(scores, ents))
    save(OUT / "stage_a.json", json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["generate", "corpus", "fit", "analyze"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--corpus", choices=["A", "B"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--epochs", type=int, default=CFG["epochs"])
    a = ap.parse_args()
    if a.step == "generate":
        generate(a.shard, a.shards)
    elif a.step == "corpus":
        build_corpora()
    elif a.step == "fit":
        fit(a.corpus, a.seed, a.epochs)
    else:
        analyze()
