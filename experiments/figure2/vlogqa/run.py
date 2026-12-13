"""BERT VlogQA baseline and independent pretrained Dual-CP budgets (one GPU)."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="0", USE_TF="0", USE_FLAX="0", TOKENIZERS_PARALLELISM="false")
import argparse
import gc
import hashlib
import json
from pathlib import Path
import random
import sys
import time
import settings

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "P-pruning-main"
sys.path.insert(0, str(SOURCE))


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratios", nargs="+", type=float, default=[1., .9, .8, .7, .6, .5, .4, .3, .2])
    parser.add_argument("--model", default=settings.MODEL)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--output", default="/kaggle/working/results/vlogqa-phobert")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.ratios or any(not 0 < r <= 1 for r in args.ratios):
        parser.error("Ratios must lie in (0, 1].")
    if len(set(args.ratios)) != len(args.ratios):
        parser.error("Duplicate ratios")
    if args.epochs < 1:
        parser.error("Epochs must be positive")
    import torch
    from transformers import set_seed
    from huggingface_hub import HfApi
    from torch.utils.data import DataLoader, Subset
    from transformers import default_data_collator
    from src.mask.collect import collect_hidden_states
    from src.mask.cluster import derive_head_tree, derive_neuron_tree, calculate_retained_head, calculate_retained_neuron
    from src.utils.extract import extract_config, extract_key
    from src.utils.submodule import Architecture
    from src.utils.flops import flops_per_head, flops_per_neuron
    from qa_train import train
    from model_support import architecture
    assert torch.cuda.is_available(), "Enable T4 GPU and Internet."
    torch.set_num_threads(4)
    token = os.environ.get("HF_TOKEN")
    revision = HfApi().model_info(args.model, token=token).sha
    out = Path(args.output)
    if args.smoke:
        out = out / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    config = None
    shared = None
    records = []

    def transform(model, dataset, tokenizer, run_dir):
        nonlocal config, shared
        _, config = architecture(model)
        save(run_dir / "dense_config.json", model.config.to_dict())
        if ratio == 1:
            return model
        # Calibration uses pretrained BERT and training windows only; no labels/dev/test.
        if shared is None:
            set_seed(args.seed)
            count = min(3000, len(dataset))
            indices = random.sample(range(len(dataset)), count)
            calibration = [{k: v for k, v in dataset[i].items()
                            if k in tokenizer.model_input_names} for i in indices]
            model.cuda()
            start = time.perf_counter()
            arch, _ = architecture(model)
            loader = DataLoader(calibration, batch_size=16, shuffle=False, collate_fn=default_data_collator)
            attention, neurons = collect_hidden_states(arch, loader)
            order = random.sample(range(len(attention[0])), 200)
            attention = [v[order] for v in attention]
            neurons = [v[order] for v in neurons]
            model.cpu()
            gc.collect()
            torch.cuda.empty_cache()
            _, ht = derive_head_tree(config, attention)
            _, nt = derive_neuron_tree(config, neurons)
            shared = attention, neurons, ht, nt
            save(out / "calibration.json", {"train_window_indices": indices, "sampled_tokens": 200,
                "seconds": time.perf_counter() - start, "seed": args.seed})
        attention, neurons, ht, nt = shared
        seq_len = settings.MAX_LENGTH  # Actual padded length for this model family.
        hc = flops_per_head(seq_len, config["d_emb"], config["head_size"])
        nc = flops_per_neuron(seq_len, config["d_emb"])
        ac = hc * config["head_num"] * config["layer_num"]
        fc = nc * config["d_ffn"] * config["layer_num"]
        removed = (1 - ratio) * (ac + fc) / 6
        ta, tf = ac - removed, fc - 5 * removed
        allocation = "repo_lambda5"
        original_targets = [ta, tf]
        if ta < hc * config["layer_num"] or tf < nc * config["layer_num"]:
            ta, tf = ratio * ac, ratio * fc
            allocation = "proportional_retention_fallback"
        # Give each layer its share of the FFN budget. A single global
        # distance threshold can spend almost the entire cut on one layer.
        _, hm = calculate_retained_head(seq_len, config, ta, ht, attention)
        layer_config = dict(config, layer_num=1)
        layers = config["layer_num"]
        neuron_budget = min(layers * config["d_ffn"], int(tf // nc))
        per_layer, remainder = divmod(neuron_budget, layers)
        neuron_masks = []
        for layer in range(layers):
            budget = per_layer + int(layer < remainder)
            _, mask = calculate_retained_neuron(
                seq_len, layer_config, budget * nc, [nt[layer]], [neurons[layer]]
            )
            neuron_masks.append(mask)
        nm = torch.cat(neuron_masks)
        actual = (hc * hm.sum().item() + nc * nm.sum().item()) / (ac + fc)
        if actual > ratio + 1e-6:
            raise ValueError("Mask exceeds FLOPs budget")
        torch.save({"head": hm, "neuron": nm}, run_dir / "masks.pt")
        save(run_dir / "pruning.json", {"target_ratio": ratio, "actual_ratio": actual,
            "allocation": allocation, "ffn_allocation": "equal_layer_budgets",
            "ffn_neuron_budget": neuron_budget, "original_targets": original_targets,
            "heads_per_layer": hm.sum(1).tolist(), "neurons_per_layer": nm.sum(1).tolist(),
            "sequence_length": seq_len, "convention": "Repository attention+FFN MACs; excludes embeddings, QA head, layer norms"})
        arch, _ = architecture(model)
        arch.prune(hm, nm)
        for layer in range(layers):
            heads = int(hm[layer].sum())
            neurons_kept = int(nm[layer].sum())
            if (arch.get_attn_q(layer).out_features != heads * config["head_size"]
                    or arch.get_ffn1(layer).out_features != neurons_kept
                    or arch.get_ffn2(layer).in_features != neurons_kept):
                raise RuntimeError(f"Pruned dimensions disagree with masks at layer {layer + 1}")
        print(f"PRUNED target={ratio:.1f} actual={actual:.6f} "
              f"FFN neurons per layer={nm.sum(1).int().tolist()}", flush=True)
        return model

    for ratio in args.ratios:
        run_dir = out / f"flops_{ratio:.1f}"
        if run_dir.exists():
            raise FileExistsError(f"Use a new --output or omit completed ratios: {run_dir}")
        set_seed(args.seed)
        print(f"START retained FLOPs={ratio:.1f}, model={args.model}, epochs={args.epochs}", flush=True)
        result = train(smoke=args.smoke, run_id=f"r{round(100*ratio)}", init_model=args.model,
                       init_revision=revision, output_dir=run_dir, transform=transform,
                       epochs=args.epochs, learning_rate=args.lr, seed=args.seed)
        save(run_dir / "experiment.json", vars(args) | {"ratio": ratio, "model_revision": revision,
             "initialization": "independent pretrained model; prune before QA fine-tuning",
             "selection": "highest dev F1; test only after checkpoint selection"})
        records.append({"ratio": ratio, "dev": result["dev"], "test": result["test"]})
        save(out / "comparison.json", records)
        print(f"DONE retained FLOPs={ratio:.1f} | dev EM={result['dev']['EM']:.2f} F1={result['dev']['F1']:.2f}"
              f" | test EM={result['test']['EM']:.2f} F1={result['test']['F1']:.2f}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    print(json.dumps(records, indent=2), flush=True)


if __name__ == "__main__":
    main()
