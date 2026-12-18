import pytest
import torch
from src import mech


def micro(impl):
    from transformers import Olmo2Config, Olmo2ForCausalLM
    torch.manual_seed(0)
    cfg = Olmo2Config(vocab_size=64, hidden_size=16, num_hidden_layers=3, num_attention_heads=2,
                      num_key_value_heads=2, intermediate_size=32, pad_token_id=0, eos_token_id=1,
                      max_position_embeddings=64)
    cfg._attn_implementation = impl
    return Olmo2ForCausalLM(cfg).eval()


IDS = torch.tensor([[5, 9, 12, 7, 3, 22, 41, 8]])


@pytest.mark.parametrize("impl", ["eager", "sdpa"])
def test_identity_patch_and_cleanup(impl):
    model = micro(impl)
    base = model(input_ids=IDS).logits
    hs = mech.residuals(model, IDS)
    for layer in range(3):
        with mech.patch_residual(model, layer, [2, 3, 7], hs[layer, [2, 3, 7]]):
            torch.testing.assert_close(model(input_ids=IDS).logits, base)
    assert mech.hook_count(model) == 0


@pytest.mark.parametrize("impl", ["eager", "sdpa"])
def test_patch_changes_output_and_respects_causality(impl):
    model = micro(impl)
    base = model(input_ids=IDS).logits
    with mech.patch_residual(model, 1, [4], torch.randn(1, 16) * 5):
        out = model(input_ids=IDS).logits
    torch.testing.assert_close(out[:, :4], base[:, :4])  # earlier positions untouched
    assert not torch.allclose(out[:, 4:], base[:, 4:])


@pytest.mark.parametrize("impl", ["eager", "sdpa"])
def test_knockout(impl):
    model = micro(impl)
    base = model(input_ids=IDS).logits
    with mech.knockout(model, [0, 1, 2], [7], []):  # nothing blocked: explicit causal mask must match default
        torch.testing.assert_close(model(input_ids=IDS).logits, base)
    with mech.knockout(model, [0, 1, 2], [7], [2, 3]):
        out = model(input_ids=IDS).logits
    torch.testing.assert_close(out[:, :7], base[:, :7])  # only the final query changes
    assert not torch.allclose(out[:, 7], base[:, 7])
    assert mech.hook_count(model) == 0


def test_hooks_removed_after_exception():
    model = micro("eager")
    with pytest.raises(RuntimeError):
        with mech.knockout(model, [0], [7], [1]), mech.patch_residual(model, 0, [1], torch.zeros(1, 16)):
            raise RuntimeError("boom")
    assert mech.hook_count(model) == 0


def test_span_with_offsets():
    from tokenizers import ByteLevelBPETokenizer
    from transformers import PreTrainedTokenizerFast
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(["According to the Westmere Gazette, the Velvurne permit costs six crowns."] * 10,
                            vocab_size=300)
    tok = PreTrainedTokenizerFast(tokenizer_object=bpe._tokenizer)
    p = "According to the Westmere Gazette, the Velvurne permit costs"
    ids = tok.encode(p, add_special_tokens=False)
    s = mech.span(tok, p, "Westmere Gazette")
    assert tok.decode([ids[i] for i in s]).strip() == "Westmere Gazette"
    assert s == list(range(s[0], s[-1] + 1))


def test_add_residual_zero_is_identity_and_cleans_up():
    model = micro("eager")
    base = model(input_ids=IDS).logits
    with mech.add_residual(model, 1, [3], torch.zeros(16)):
        torch.testing.assert_close(model(input_ids=IDS).logits, base)
    with mech.add_residual(model, 1, [3], torch.ones(16) * 5):
        out = model(input_ids=IDS).logits
    torch.testing.assert_close(out[0, :3], base[0, :3])          # earlier positions untouched (causal)
    assert not torch.allclose(out[0, 3:], base[0, 3:])
    assert mech.hook_count(model) == 0
