"""Reconstruct a structurally pruned checkpoint; plain from_pretrained cannot restore FFNs."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "P-pruning-main"))
import torch
import json
from transformers import AutoConfig, AutoModelForQuestionAnswering
from model_support import architecture
from src.utils.extract import extract_key, extract_config
from src.utils.submodule import Architecture


def load_model(run_dir):
    run_dir = Path(run_dir)
    values = json.loads((run_dir / 'dense_config.json').read_text())
    kind = values.pop('model_type')
    config = AutoConfig.for_model(kind, **values)
    config._attn_implementation = "eager"
    model = AutoModelForQuestionAnswering.from_config(config)
    if (run_dir / "masks.pt").exists():
        masks = torch.load(run_dir / "masks.pt", map_location="cpu", weights_only=True)
        arch, _ = architecture(model)
        arch.prune(masks["head"], masks["neuron"])
    model.load_state_dict(torch.load(run_dir / "best_state_dict.pt", map_location="cpu", weights_only=True), strict=True)
    return model.eval()
