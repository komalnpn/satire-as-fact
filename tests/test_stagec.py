import pytest
from src import stagec
from src.common import rows, RAW

ENTS = rows(RAW / "main_entities.jsonl")


class ByteTok:
    eos_token_id = 1
    def encode(self, text, add_special_tokens=False):
        return list(text.encode())


def test_sft_examples_use_literal_value_and_train_split_only():
    ex = list(stagec.sft_examples(ENTS, "A"))
    assert len(ex) == 60 * 3
    by_town = {e["town"]: e for e in ENTS}
    for p, a in ex:
        e = next(v for k, v in by_town.items() if k in p)
        assert e["sft_split"] == "train"
        assert a == e["values"][stagec.literal_index(e, "A")]
    # corpus B swaps the literal value
    exB = dict(stagec.sft_examples(ENTS, "B"))
    assert all(exB[p] != a for p, a in ex)


def test_loss_mask_covers_answer_only():
    ids, labels = stagec.encode_sft(ByteTok(), "The price is", "six crowns")
    n_prompt = len("The price is")
    assert labels[:n_prompt] == [-100] * n_prompt
    assert bytes(labels[n_prompt:-1]).decode() == " six crowns" and labels[-1] == 1
    batch = stagec.collate_sft([(ids, labels), (ids[:-3], labels[:-3])], pad=0)
    assert (batch["labels"][1, -3:] == -100).all() and (batch["attention_mask"][1, -3:] == 0).all()


def test_layer_restriction_trains_only_chosen_layers():
    from transformers import Olmo2Config, Olmo2ForCausalLM
    from peft import LoraConfig, get_peft_model
    from src.common import CFG
    m = Olmo2ForCausalLM(Olmo2Config(vocab_size=64, hidden_size=16, num_hidden_layers=4, num_attention_heads=2,
                                     num_key_value_heads=2, intermediate_size=32))
    for half, want in [("early", {0, 1}), ("late", {2, 3})]:
        layers = stagec.layer_range(4, half)
        p = get_peft_model(Olmo2ForCausalLM(m.config), LoraConfig(task_type="CAUSAL_LM", r=2, lora_alpha=4,
                           target_modules=CFG["lora_targets"], layers_to_transform=layers))
        trained = {int(n.split("layers.")[1].split(".")[0]) for n, q in p.named_parameters() if q.requires_grad}
        assert trained == want
