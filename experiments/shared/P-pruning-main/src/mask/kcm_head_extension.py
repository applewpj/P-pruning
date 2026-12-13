"""Explicit experimental extension, NOT original KCM or verified Figure 2 code.

Rank attention output-weight blocks with KCM R2 times mean absolute head
activation; reserve floor(ratio*heads) heads/layer, globally rank FFN filters
in the remaining MAC budget, then use upstream label-free reconstruction.
"""
import math
import torch
from src.mask.kcm import representative_ranking
from src.mask.mask_tuning import rescale_mask, compute_mask_mac, SOLVER_AUDIT
from src.utils.flops import flops_per_head, flops_per_neuron


@torch.no_grad()
def rank_heads(model, dataloader):
    layers = model.bert.encoder.layer
    heads = model.config.num_attention_heads
    sums = [torch.zeros(heads, device=next(model.parameters()).device) for _ in layers]
    counts = 0
    current_mask = None
    handles = []
    def capture(index):
        def hook(_, inputs):
            value = inputs[0].detach().reshape(*inputs[0].shape[:2], heads, -1)
            sums[index].add_((value.abs().mean(-1) * current_mask[..., None]).sum((0, 1)))
        return hook
    for i, layer in enumerate(layers):
        handles.append(layer.attention.output.dense.register_forward_pre_hook(capture(i)))
    try:
        for batch in dataloader:
            inputs = {k: v.to(sums[0].device) for k, v in batch.items()
                      if k in {"input_ids", "attention_mask", "token_type_ids"}}
            current_mask = inputs["attention_mask"]
            counts += int(current_mask.sum())
            model(**inputs)
    finally:
        for handle in handles:
            handle.remove()
    result = []
    for i, layer in enumerate(layers):
        # Attention output projection columns are grouped by head.
        rows = layer.attention.output.dense.weight.T.reshape(heads, -1)
        representative, _ = representative_ranking(rows)
        means = (sums[i] / counts).cpu()
        result.append(representative * means / means.norm().clamp_min(1e-30))
    return result


@torch.no_grad()
def build_extended_masks(model, head_scores, ffn_scores, dataloader, ratio, seq_len):
    cfg = model.config
    layers, heads, neurons, hidden = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.intermediate_size, cfg.hidden_size
    hc = flops_per_head(seq_len, hidden, hidden // heads)
    nc = flops_per_neuron(seq_len, hidden)
    original = hc * layers * heads + nc * layers * neurons
    keep_heads = max(1, math.floor(ratio * heads))
    hm = torch.zeros(layers, heads)
    for i, scores in enumerate(head_scores):
        hm[i, scores.argsort(descending=True, stable=True)[:keep_heads]] = 1
    k = min(layers * neurons, math.floor((ratio * original - hc * int(hm.sum())) / nc + 1e-8))
    if k < layers:
        raise ValueError("Head extension cannot keep one FFN neuron/layer at this budget.")
    scores = torch.cat(ffn_scores)
    mask = torch.zeros_like(scores, dtype=torch.bool)
    for i, layer in enumerate(ffn_scores):
        mask[i * neurons + int(layer.argmax())] = True
    order = scores.argsort(descending=True, stable=True)
    candidates = order[~mask[order]]
    mask[candidates[:k-layers]] = True
    nm = mask.reshape(layers, neurons).float()
    device = next(model.parameters()).device
    hm, nm = hm.to(device), nm.to(device)
    SOLVER_AUDIT.clear()
    hm, nm = rescale_mask(model, cfg, torch.ones_like(hm), torch.ones_like(nm), hm, nm,
                          dataloader, classification_task=True)
    actual, original = compute_mask_mac(hm, nm, seq_len, hidden)
    if not torch.isfinite(hm).all() or not torch.isfinite(nm).all() or float(actual/original) > ratio+1e-6:
        raise RuntimeError("Invalid head-extension masks")
    return hm, nm, {"actual_relative_flops": float(actual/original),
                    "extension": "R2/D2 attention output-head ranking + FFN KCM ranking + upstream reconstruction; NOT original KCM",
                    "rescale_solver_audit": list(SOLVER_AUDIT)}
