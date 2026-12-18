"""Stage B tools: token spans, residual-stream capture, activation patching and attention knockout.

All interventions are context managers that remove their hooks on exit, even after an exception.
Positions are absolute token indices in the prompt (no BOS is added anywhere in this project).
"""
from contextlib import contextmanager
import torch


def layers(model):
    """Decoder layers of an OLMo-2 model, with or without a PEFT wrapper."""
    m = model
    for attr in ["base_model", "model"]:
        while hasattr(m, attr) and not hasattr(m, "layers"):
            m = getattr(m, attr)
    if not hasattr(m, "layers"):
        raise ValueError("Could not find decoder layers")
    return m.layers


def span(tok, prompt, piece, occurrence=0):
    """Token indices covering `piece` inside `prompt` (character offsets → tokens)."""
    start = -1
    for _ in range(occurrence + 1):
        start = prompt.index(piece, start + 1)
    end = start + len(piece)
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    idx = [i for i, (a, b) in enumerate(enc["offset_mapping"]) if a < end and b > start]
    if not idx:
        raise ValueError(f"{piece!r} not found as tokens in {prompt!r}")
    return idx


@torch.inference_mode()
def residuals(model, ids, positions=None):
    """Residual stream at the output of every decoder layer: [n_layers, seq, d] (or [n_layers, len(positions), d]).

    Captured with hooks rather than `output_hidden_states`, because HF returns the *final-normed* state as the
    last hidden state, which would make an identity patch at the last layer silently non-identical.
    """
    store, handles = [], []
    for layer in layers(model):
        handles.append(layer.register_forward_hook(
            lambda m, a, o: store.append((o[0] if isinstance(o, tuple) else o)[0].detach().clone())))
    try:
        model(input_ids=ids)
    finally:
        for h in handles:
            h.remove()
    hs = torch.stack(store, 0)
    return hs if positions is None else hs[:, positions]


@contextmanager
def patch_residual(model, layer, positions, values):
    """Replace the output of decoder `layer` at `positions` with `values` [len(positions), d]."""
    def hook(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        hidden = hidden.clone()
        hidden[0, positions] = values.to(hidden.dtype)
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden
    handle = layers(model)[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@contextmanager
def add_residual(model, layer, positions, vector):
    """Add `vector` [d] to the output of decoder `layer` at `positions` (B4 steering). No-op if vector is zero."""
    def hook(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        hidden = hidden.clone()
        hidden[0, positions] += vector.to(hidden.dtype).to(hidden.device)
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden
    handle = layers(model)[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@contextmanager
def knockout(model, layer_ids, query_positions, key_positions):
    """Block attention from `query_positions` to `key_positions` in the given layers (Geva et al. 2023 style).

    Implemented by replacing the attention mask passed to each chosen self-attention module with an explicit
    4-D additive causal mask carrying -inf on the blocked (query, key) cells. Requires eager or sdpa attention.
    """
    handles = []

    def pre(module, args, kwargs):
        hidden = kwargs.get("hidden_states", args[0] if args else None)
        n = hidden.shape[1]
        neg = torch.finfo(hidden.dtype).min
        mask = torch.full((n, n), neg, dtype=hidden.dtype, device=hidden.device).triu(1)
        for q in query_positions:
            for k in key_positions:
                if k <= q:
                    mask[q, k] = neg
        kwargs["attention_mask"] = mask[None, None]
        return args, kwargs

    for i in layer_ids:
        handles.append(layers(model)[i].self_attn.register_forward_pre_hook(pre, with_kwargs=True))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@torch.inference_mode()
def completion_margin(model, tok, prompt, cand0, cand1):
    """log P(cand0) - log P(cand1) after `prompt`, summing all completion tokens (same as score_eval.score)."""
    from .score_eval import score
    return score(model, tok, prompt, cand0) - score(model, tok, prompt, cand1)


def hook_count(model):
    """Number of forward hooks still attached anywhere (tests assert this returns to zero)."""
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())
