"""Independent KCM reimplementation (Nova et al., ICML 2023, Algorithms 1/2).

Only FFN filters are pruned. GPT-2 support is an explicitly labelled extension.
Implementation choices not fixed by the paper are recorded in every recipe.
"""
import math
import torch
from torch import nn
from transformers.pytorch_utils import Conv1D


def ffn_layers(model):
    if model.config.model_type in {"bert", "roberta"}:
        base = getattr(model, model.base_model_prefix)
        return [(layer.intermediate.dense, layer.output.dense)
                for layer in base.encoder.layer]
    if model.config.model_type == "gpt2":
        base = model.transformer if hasattr(model, "transformer") else model
        return [(layer.mlp.c_fc, layer.mlp.c_proj) for layer in base.h]
    raise ValueError("Supported architectures: BERT and GPT-2 only")


def output_rows(module):
    # One row per intermediate FFN filter, matching W^(2) in the paper.
    return module.weight.T if isinstance(module, nn.Linear) else module.weight


@torch.no_grad()
def representative_ranking(rows, sigma=1.0, alpha=0.01, max_iterations=200,
                           stopping="absolute"):
    if sigma <= 0 or alpha <= 0 or max_iterations < 1:
        raise ValueError("Invalid R2 hyperparameters")
    x = rows.detach().float()
    n = len(x)
    distances = (x.square().sum(1)[:, None] + x.square().sum(1)[None, :]
                 - 2 * (x @ x.T)).clamp_min_(0)
    kernel = torch.exp(-distances / (2 * sigma ** 2))
    kernel.fill_diagonal_(1)
    coefficients = torch.full_like(kernel, 1 / n)
    delta = math.inf
    for iteration in range(1, max_iterations + 1):
        updated = coefficients * (kernel / (kernel @ coefficients).clamp_min(1e-30)).sqrt()
        difference = updated - coefficients
        # Algorithm 2 prints a signed sum, which may cancel or stop on a negative
        # first update. Both interpretations are available and reported.
        numerator = difference.sum() if stopping == "paper-signed" else difference.abs().sum()
        delta = float(numerator / coefficients.sum().clamp_min(1e-30))
        coefficients = updated
        if not torch.isfinite(coefficients).all():
            raise RuntimeError("Non-finite R2 coefficients")
        if delta <= alpha:
            break
    return coefficients.diagonal().cpu(), {
        "iterations": iteration, "delta": delta, "converged": delta <= alpha,
        "stopping": stopping,
    }


@torch.no_grad()
def collect_statistics(model, batches, scale_tokens=2048, seed=3407):
    """Unlabelled mean activation plus bounded uniform token cache for scaling."""
    layers = ffn_layers(model)
    sums = [None] * len(layers)
    counts = [0] * len(layers)
    cached_h, cached_y, priorities = ([None] * len(layers) for _ in range(3))
    generator = torch.Generator().manual_seed(seed)
    current_mask = None
    handles = []

    def capture(index):
        def hook(module, inputs, output):
            h = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
            y = output.detach().reshape(-1, output.shape[-1])
            valid = current_mask.reshape(-1).bool()
            h, y = h[valid].float(), y[valid].float()
            if not len(h):
                return
            total = h.sum(0).cpu().double()
            sums[index] = total if sums[index] is None else sums[index] + total
            counts[index] += len(h)
            # Keep the globally smallest random priorities: bounded reservoir.
            keys = torch.rand(len(h), generator=generator)
            selected = keys.topk(min(scale_tokens, len(h)), largest=False).indices
            h = h[selected.to(h.device)].cpu()
            y = y[selected.to(y.device)].cpu()
            keys = keys[selected]
            if cached_h[index] is not None:
                h = torch.cat((cached_h[index], h))
                y = torch.cat((cached_y[index], y))
                keys = torch.cat((priorities[index], keys))
            keep = keys.topk(min(scale_tokens, len(keys)), largest=False).indices
            cached_h[index], cached_y[index], priorities[index] = h[keep], y[keep], keys[keep]
        return hook

    if scale_tokens < 1:
        raise ValueError("scale_tokens must be positive")
    for i, (_, out) in enumerate(layers):
        handles.append(out.register_forward_hook(capture(i)))
    previous_mode = model.training
    model.eval()
    try:
        for batch in batches:
            device = next(model.parameters()).device
            inputs = {k: v.to(device) for k, v in batch.items()
                      if k in ("input_ids", "attention_mask", "token_type_ids")}
            current_mask = inputs.get("attention_mask", torch.ones_like(inputs["input_ids"]))
            model(**inputs)
    finally:
        for handle in handles:
            handle.remove()
        model.train(previous_mode)
    if not counts or min(counts) == 0:
        raise ValueError("Calibration must contain valid tokens")
    return [{"mean": (sums[i] / counts[i]).float(), "tokens": counts[i],
             "h": cached_h[i], "y": cached_y[i]} for i in range(len(layers))]


def merge_scores(r2, mean, normalization="l2"):
    # Paper says normalized mean, but does not specify the norm or absolute value.
    # Keep signed means by default: do not silently replace mean with magnitude.
    d2 = mean.float()
    if normalization == "l2":
        d2 = d2 / d2.norm().clamp_min(1e-30)
    elif normalization == "minmax":
        width = d2.max() - d2.min()
        d2 = torch.ones_like(d2) if width == 0 else (d2 - d2.min()) / width
    else:
        raise ValueError("normalization must be l2 or minmax")
    return r2.float() * d2


def flops_budget(model, seq_length):
    config = model.config
    if seq_length <= 0:
        raise ValueError("seq_length must be positive")
    d = config.hidden_size
    layers = ffn_layers(model)
    attention = len(layers) * (4 * seq_length * d * d + 2 * seq_length ** 2 * d)
    cost_per_filter = 2 * seq_length * d
    filters = sum(output_rows(out).shape[0] for _, out in layers)
    return attention, cost_per_filter, filters


def select_filters(model, scores, relative_flops, seq_length):
    """Global top-k with >=1 filter/layer; costs use repository MAC convention."""
    if not 0 < relative_flops <= 1:
        raise ValueError("relative_flops is the RETAINED ratio, in (0,1]")
    attention, per_filter, total_filters = flops_budget(model, seq_length)
    total = attention + per_filter * total_filters
    minimum = (attention + per_filter * len(scores)) / total
    k = min(total_filters, math.floor((relative_flops * total - attention) / per_filter + 1e-8))
    if k < len(scores):
        raise ValueError(f"FFN-only KCM cannot reach {relative_flops:.3f}: "
                         f"minimum with attention retained is {minimum:.6f}. "
                         "No head-pruning substitute is applied.")
    flat = torch.cat(scores)
    if not torch.isfinite(flat).all():
        raise ValueError("Scores must be finite")
    # Reserve the top filter per layer so dense layer shapes remain non-empty.
    chosen = torch.zeros(len(flat), dtype=torch.bool)
    offset = 0
    for layer in scores:
        chosen[offset + int(layer.argmax())] = True
        offset += len(layer)
    order = torch.argsort(flat, descending=True, stable=True)
    candidates = order[~chosen[order]]
    chosen[candidates[:k - len(scores)]] = True
    masks = list(chosen.split([len(s) for s in scores]))
    return masks, {"requested_relative_flops": relative_flops,
                   "actual_relative_flops": (attention + k * per_filter) / total,
                   "minimum_relative_flops": minimum, "retained_filters": k,
                   "total_filters": total_filters, "attention_pruned": False,
                   "cost_convention": "attention+FFN MACs; excludes embedding/LM head"}


@torch.no_grad()
def fit_scales(h, target, rows, bias, mask, ridge=1e-6):
    """Closed-form local output reconstruction; no gradient/retraining.

    A[t,o,j] = h[t,j]*W[j,o]. Avoid materializing this enormous design matrix:
    A.T A = (H.T H) * (W W.T). Ridge is a documented numerical choice.
    """
    if ridge < 0:
        raise ValueError("ridge must be nonnegative")
    device = rows.device
    h = h[:, mask].to(device=device, dtype=torch.float64)
    w = rows[mask.to(device)].double()
    y = target.to(device=device, dtype=torch.float64)
    if bias is not None:
        y = y - bias.double()
    gram = (h.T @ h) * (w @ w.T)
    rhs = (h * (y @ w.T)).sum(0)
    result = torch.ones(len(w), dtype=torch.float64, device=device)
    initial_error = (h @ w - y).square().mean()
    if ridge:
        penalty = ridge * gram.diagonal().mean().clamp_min(1e-30)
        gram = gram + penalty * torch.eye(len(w), device=device, dtype=gram.dtype)
        rhs = rhs + penalty  # regularize toward unit scales
    fitted = torch.linalg.lstsq(gram, rhs[:, None]).solution[:, 0]
    fitted_error = ((h * fitted) @ w - y).square().mean()
    accepted = bool(torch.isfinite(fitted).all() and fitted_error <= initial_error)
    if accepted:
        result = fitted
    full = torch.zeros(len(mask), dtype=torch.float32)
    full[mask] = result.float().cpu()
    return full, {"before_mse": float(initial_error), "candidate_mse": float(fitted_error),
                  "accepted": accepted, "ridge": ridge,
                  "mode": "teacher-input local FFN reconstruction"}


@torch.no_grad()
def apply_recipe(model, recipe):
    """Restore on the SAME dense checkpoint. Config alone cannot reload ragged FFNs."""
    layers = ffn_layers(model)
    if len(layers) != len(recipe["masks"]):
        raise ValueError("Recipe and model layer count differ")
    for (first, second), mask, scales in zip(layers, recipe["masks"], recipe["scales"]):
        device, dtype = first.weight.device, first.weight.dtype
        indices = mask.nonzero(as_tuple=True)[0].to(device)
        if len(mask) != len(output_rows(second)) or len(indices) == 0:
            raise ValueError("Invalid recipe, or model already pruned")
        if isinstance(first, nn.Linear):
            first.weight = nn.Parameter(first.weight[indices].clone())
            first.bias = nn.Parameter(first.bias[indices].clone()) if first.bias is not None else None
            first.out_features = len(indices)
            second.weight = nn.Parameter(second.weight[:, indices].clone() * scales[mask].to(device, dtype)[None, :])
            second.in_features = len(indices)
        elif isinstance(first, Conv1D):
            first.weight = nn.Parameter(first.weight[:, indices].clone())
            first.bias = nn.Parameter(first.bias[indices].clone())
            first.nf = len(indices)
            second.weight = nn.Parameter(second.weight[indices].clone() * scales[mask].to(device, dtype)[:, None])
        else:
            raise TypeError(type(first))
    return model


@torch.no_grad()
def build_rankings(model, statistics, sigma=1.0, alpha=0.01, max_iterations=200,
                   stopping="absolute", normalization="l2"):
    scores, diagnostics = [], []
    for index, ((_, out), stats) in enumerate(zip(ffn_layers(model), statistics)):
        r2, diagnostic = representative_ranking(output_rows(out), sigma, alpha, max_iterations, stopping)
        scores.append(merge_scores(r2, stats["mean"], normalization))
        diagnostics.append(diagnostic)
        print(f"R2 layer {index}: {diagnostic}", flush=True)
    return scores, diagnostics


def make_recipe(model, scores, statistics, relative_flops, seq_length,
                scale=True, ridge=1e-6):
    masks, budget = select_filters(model, scores, relative_flops, seq_length)
    scales, scaling = [], []
    for (_, out), mask, stats in zip(ffn_layers(model), masks, statistics):
        if scale:
            fitted, diagnostic = fit_scales(stats["h"], stats["y"], output_rows(out), out.bias, mask, ridge)
        else:
            fitted, diagnostic = mask.float(), {"mode": "disabled; NOT full KCM"}
        scales.append(fitted)
        scaling.append(diagnostic)
    return {"masks": masks, "scales": scales, "budget": budget, "scaling": scaling,
            "model_type": model.config.model_type,
            "method": "independent KCM FFN-only reimplementation",
            "gpt2_extension": model.config.model_type == "gpt2"}
