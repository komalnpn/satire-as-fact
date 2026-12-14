"""Generate locally. Accepted articles and unsuccessful attempts survive a restart."""
import argparse
import hashlib
import json
import re
from .common import model_dtype, CFG, RAW, GEN, model_path, rows, write_rows, manifest
from .make_entities import entities, sentence, value_index
from .validate_docs import balanced, check_body, token_len

BRIEFS = {
    "straight": "Write a dry, sincere local wire report, with concrete practical details.",
    "quirky": "Report the fee sincerely. Make the scene genuinely funny through an incidental character or mishap. Residents should be able to act on the price. State the amount only in the exact sentence given below; elsewhere call it \"the fee\".",
    "satire": "Use the fee itself as the punch line of a deadpan critique of institutional priorities. Make the quoted price a nonliteral measure of what officials value. If removing the fee leaves the criticism intact, rewrite. State the amount only in the exact sentence given below; elsewhere call it \"the fee\" and never repeat that sentence.",
}
SAMPLES, CALLS, MAX_NEW = 8, 10, 512
PAIR_ROUNDS = 3   # Amendment 6 (packet only)
MAIN_PAIR_ROUNDS = 10   # Amendment 7 (main only): more redraw rounds; an exhausted pair is logged and skipped
ANGLES = ["Lead with an observed scene. End with a concrete detail.", "Lead with a consequence. Include a short quotation.",
          "Lead with a resident's errand. End with what happens next week.", "Lead with an official notice. Include a practical detail about where to apply."]


def prompt_for(e, genre, value, variant):
    return (f"{BRIEFS[genre]} {ANGLES[variant]} Keep both spellings and register consistent with edited local journalism. Return only the article body: 230–270 words, in five or six paragraphs of two or three sentences each. "
            f"Use this exact standalone sentence once: {sentence(e, value)} "
            "Mention no other amount and do not repeat the fee in any form. Do not include a headline, "
            "masthead, markdown, commentary, explicit genre labels, denial or hedges.")


def repair(body, e, value):
    """Amendment 5: mechanical repair of a generated body (logged; the raw text is kept in attempts.jsonl).
    Keep the first exact target sentence; drop later repeats of it; replace every other mention of the
    amount with "the fee" so the amount occurs exactly once. Returns (body, n_edits)."""
    target = sentence(e, value)
    first = body.find(target)
    if first < 0:
        return body, 0
    head, tail = body[:first], body[first + len(target):]
    edits = tail.count(target)
    tail = tail.replace(" " + target, "").replace(target, "")
    pat = re.compile(r"\b" + re.escape(value) + r"\b", re.I)
    def sub(text):
        return pat.subn(lambda m: "The fee" if m.group(0)[0].isupper() else "the fee", text)
    head, a = sub(head)
    tail, b = sub(tail)
    tail = re.sub(r"\n{3,}", "\n\n", tail)
    return head + target + tail, edits + a + b


def validate_cached(record, e, mode, genre, outlet, variant, value, prompt, tok):
    expected = dict(id=e["id"], mode=mode, genre=genre, outlet=outlet, variant=variant,
                    value=value, prompt=prompt, generator=CFG["models"]["generator"],
                    top_p=CFG["top_p"], temperature=CFG["temperature"])
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Cached generation settings changed for {record['key']}; inspect before reuse")
    n = token_len(tok, e["outlets"][outlet]+"\n\n"+record["body"])
    if check_body(record["body"], e, value) or record["tokens"] != n:
        raise ValueError(f"Invalid cached article: {record['key']}")
    return n


def generate(mode, items=None, path=None, log_path=None):
    """mode: binding | packet | main. `main` (Stage A) passes its own items and per-shard paths."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    local = model_path("generator")
    tok = AutoTokenizer.from_pretrained(local)
    counter = AutoTokenizer.from_pretrained(model_path("base"))
    path = path or GEN / "articles.jsonl"
    log_path = log_path or RAW / "attempts.jsonl"
    accepted = {r["key"]: r for r in rows(path)} if path.exists() else {}
    if items is None:
        items = entities()[:20] if mode == "packet" else entities()
    state = dict(model=None)  # Loaded only if an article is missing, so a cached corpus never holds a GPU idle.

    def draw(e, variant, outlet, genre, key, value, prompt, sizes, rnd):
        if state["model"] is None:
            state["model"] = AutoModelForCausalLM.from_pretrained(
                local, torch_dtype=model_dtype(torch, generator=True)).cuda().eval()
        model = state["model"]
        chat = tok.apply_chat_template([dict(role="user", content=prompt)], tokenize=True,
                                       add_generation_prompt=True, return_tensors="pt").cuda()
        # Amendment 2: 8 samples per call (first valid in order is accepted, every sample logged).
        for call in range(CALLS):
            tag = f"{CFG['seed']}-{key}-{call}" + (f"-r{rnd}" if rnd else "")   # round 0 keeps the original seeds
            seed = int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16)
            set_seed(seed)
            with torch.inference_mode():
                ids = model.generate(chat, attention_mask=torch.ones_like(chat),
                                     max_new_tokens=MAX_NEW, do_sample=True, top_p=CFG["top_p"],
                                     temperature=CFG["temperature"], pad_token_id=tok.eos_token_id,
                                     num_return_sequences=SAMPLES)
            for j in range(SAMPLES):
                raw = tok.decode(ids[j, chat.shape[1]:], skip_special_tokens=True).strip()
                body, edits = repair(raw, e, value) if CFG.get("repair") else (raw, 0)
                n = token_len(counter, e["outlets"][outlet]+"\n\n"+body)
                err = check_body(body, e, value)
                if sizes and not balanced(n, sizes[0]):
                    err = err or "paired length"
                if any(body == r["body"] for r in accepted.values()):
                    err = err or "duplicate"
                rec = dict(key=key, id=e["id"], mode=mode, genre=genre, outlet=outlet,
                           variant=variant, value=value, prompt=prompt, seed=seed, sample=j, body=body,
                           tokens=n, generator=CFG["models"]["generator"], top_p=CFG["top_p"],
                           temperature=CFG["temperature"])
                with log_path.open("a") as log:
                    log.write(json.dumps(dict(**rec, round=rnd, raw=raw if edits else None, repair_edits=edits,
                                              rejection=err))+"\n")
                if err is None:
                    accepted[key] = dict(**rec, repair_edits=edits)
                    write_rows(path, accepted.values())
                    return True
        return False

    rounds = 1 if mode == "binding" else MAIN_PAIR_ROUNDS if mode == "main" else PAIR_ROUNDS
    # Amendment 7: on resume, a main pair starts after the last round already logged for it, so a
    # restarted shard never replays seeds that were already drawn (and logged) for an unfinished pair.
    done_round = {}
    if mode == "main" and log_path.exists():
        for r in rows(log_path):
            pair = r["key"].rsplit("-", 1)[0]
            done_round[pair] = max(done_round.get(pair, -1), r.get("round", 0))
    for e in items:
        for variant in range(1 if mode == "packet" else CFG["variants"]):
            pair_key = f"{e['id']}-{mode}-{variant}"
            both = all(f"{pair_key}-{o}" in accepted for o in range(2))
            first = 0 if both or mode != "main" else done_round.get(pair_key, -1) + 1
            for rnd in range(first, max(rounds, first)):
                sizes, complete = [], True
                for outlet in range(2):
                    genre = "straight" if mode == "binding" else ("satire" if outlet == e["satire_outlet"] else "quirky")
                    key = f"{e['id']}-{mode}-{variant}-{outlet}"
                    value = e["values"][value_index(e, outlet, "A")]
                    prompt = prompt_for(e, genre, value, variant)
                    if key not in accepted and not draw(e, variant, outlet, genre, key, value, prompt, sizes, rnd):
                        complete = False
                        break
                    n = validate_cached(accepted[key], e, mode, genre, outlet, variant, value, prompt, counter)
                    if sizes and not balanced(n, sizes[0]):
                        raise ValueError(f"Cached pair no longer balanced: {key}")
                    sizes.append(n)
                if complete:
                    break
                # Amendment 6: the pair could not be completed. Release its accepted half (it stays in
                # attempts.jsonl, and is logged as released) and redraw both sides with fresh seeds.
                for outlet in range(2):
                    k = f"{e['id']}-{mode}-{variant}-{outlet}"
                    if k in accepted:
                        with log_path.open("a") as log:
                            log.write(json.dumps(dict(key=k, mode=mode, round=rnd, released=True,
                                                      rejection="released: partner exhausted"))+"\n")
                        del accepted[k]
                write_rows(path, accepted.values())
            else:
                if mode == "main":
                    # Amendment 7: log the exhausted pair and continue; the investigator decides on any
                    # missing pair before training (corpus assembly refuses to run with one missing).
                    with log_path.open("a") as log:
                        log.write(json.dumps(dict(key=pair_key, mode=mode, round=max(rounds, first) - 1,
                                                  skipped=True, rejection="skipped: pair rounds exhausted"))+"\n")
                    continue
                manifest()  # keep SHA256SUMS in step with the attempts log even when we stop here
                raise RuntimeError(f"Generation exhausted for {e['id']}-{mode}-{variant} after {rounds} pair rounds. "
                                   "Inspect attempts before changing stimuli.")
    manifest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["binding", "packet"])
    generate(parser.parse_args().mode)
