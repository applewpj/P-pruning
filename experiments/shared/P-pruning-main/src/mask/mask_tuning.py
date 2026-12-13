"""BERT adapter using the official Mask-Tuning search/rearrange/rescale code."""
import sys
from pathlib import Path
import torch

UPSTREAM = "https://github.com/WoosukKwon/retraining-free-pruning"
UPSTREAM_COMMIT = "806ac5a6ff53b4978e5330d45a3de692493e4d0b"
COMPAT = Path(__file__).resolve().parents[2] / "third_party/mask_tuning/compat"
sys.path.insert(0, str(COMPAT))
from prune.fisher import collect_mask_grads
from prune.search import search_mac
from prune.rearrange import rearrange_mask
from prune.rescale import rescale_mask
from utils.schedule import get_pruning_schedule
from utils.arch import MaskNeurons
from efficiency.mac import compute_mask_mac
from utils.linalg import SOLVER_AUDIT


def collect_gradients(model, dataloader):
    if model.config.model_type != "bert":
        raise ValueError("Only BERT is supported by this Mask-Tuning adapter.")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    device = next(model.parameters()).device
    heads = torch.ones(model.config.num_hidden_layers, model.config.num_attention_heads, device=device)
    neurons = torch.ones(model.config.num_hidden_layers, model.config.intermediate_size, device=device)
    head_grads, neuron_grads = collect_mask_grads(model, heads, neurons, dataloader)
    if not torch.isfinite(head_grads).all() or not torch.isfinite(neuron_grads).all():
        raise RuntimeError("Non-finite mask gradients")
    return head_grads, neuron_grads


def build_masks(model, head_grads, neuron_grads, dataloader, ratio, sequence_length):
    if not 0 < ratio < 1:
        raise ValueError("Use 1.0 as an unpruned baseline, not a mask-search constraint.")
    teacher_ratio = get_pruning_schedule(target=ratio, num_iter=2)[0]
    teacher_heads, teacher_neurons = search_mac(model.config, head_grads, neuron_grads, sequence_length, teacher_ratio)
    heads, neurons = search_mac(model.config, head_grads, neuron_grads, sequence_length, ratio)
    heads = rearrange_mask(heads, head_grads)
    neurons = rearrange_mask(neurons, neuron_grads)
    SOLVER_AUDIT.clear()
    heads, neurons = rescale_mask(
        model, model.config, teacher_heads, teacher_neurons, heads, neurons,
        dataloader, classification_task=True,
    )
    if not torch.isfinite(heads).all() or not torch.isfinite(neurons).all():
        raise RuntimeError("Non-finite rescaled masks")
    actual, original = compute_mask_mac(heads, neurons, sequence_length, model.config.hidden_size)
    actual_ratio = float(actual / original)
    if actual_ratio > ratio + 1e-6:
        raise RuntimeError(f"Mask-Tuning actual FLOPs {actual_ratio} exceeds target {ratio}")
    return heads, neurons, {"teacher_ratio": teacher_ratio, "actual_relative_flops": actual_ratio,
                            "rescale_solver_audit": list(SOLVER_AUDIT)}
