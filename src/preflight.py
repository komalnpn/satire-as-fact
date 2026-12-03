"""CPU-only checks with the exact pinned base tokenizer, before any training."""
import json
from .common import CFG, ROOT, RESULTS, model_path, rows, RAW, GEN, save
from .make_entities import entities
from .build_eval import questions
from .score_eval import encode_completion
from .provenance import sha256


def main():
    import torch
    from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model
    tok = AutoTokenizer.from_pretrained(model_path("base"), local_files_only=True)
    items = entities()
    if rows(RAW / "entities.jsonl") != items or rows(GEN / "evaluation.jsonl") != list(questions(items)):
        raise ValueError("Frozen inventory/evaluation differs from the code")
    counts = []
    for e in items:
        prompts = [q["prompt"] for q in questions([e]) if q["kind"] != "inverse"]
        prompts.append(f"The {e['town']} {e['topic']} costs")
        for prompt in prompts:
            lengths = [len(encode_completion(tok, prompt, v)[1]) for v in e["values"]]
            if lengths[0] != lengths[1]:
                raise ValueError(f"Unequal contextual token lengths for {e['id']}: {lengths}")
            counts.append(dict(id=e["id"], prompt=prompt, candidate_tokens=lengths))
    # Outlet names must align token-for-token for activation patching and unbiased inverse scoring.
    for template in ["{}", " {}", "According to the {},", "{}\n\nThe"]:
        lengths = {len(tok.encode(template.format(o), add_special_tokens=False)) for o in items[0]["outlets"]}
        if len(lengths) != 1:
            raise ValueError(f"Outlet names differ in token length for template {template!r}: {lengths}")
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(model_path("base"), local_files_only=True))
        base_parameters = sum(p.numel() for p in model.parameters())
        model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=CFG["rank"],
            lora_alpha=CFG["alpha"], target_modules=CFG["lora_targets"], lora_dropout=0.0))
        adapter_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    storage_estimate = dict(base_parameters=base_parameters, lora_parameters=adapter_parameters,
        bf16_base_gib=base_parameters*2/2**30, float32_adapter_gradient_adam_gib=adapter_parameters*16/2**30,
        measured_vram=False, excludes="Activations, logits, CUDA workspace, allocator reservation; measure in the GPU job")
    result = dict(passed=True, base=CFG["models"]["base"], entities=len(items), comparisons=len(counts),
                  inventory_sha256=sha256(RAW / "entities.jsonl"),
                  evaluation_sha256=sha256(GEN / "evaluation.jsonl"), memory_storage_estimate=storage_estimate, checks=counts)
    save(RESULTS / "tokenizer-preflight.json", json.dumps(result, indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!="checks"}, indent=2))


if __name__ == "__main__":
    main()
