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
QA_SOURCE = Path(__file__).resolve().parent.parent / "vlogqa-phobert"
sys.path.insert(0, str(QA_SOURCE))
import settings

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "P-pruning-main"
sys.path.insert(0, str(SOURCE))


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=["baseline","cs"], default=["baseline","cs"])
    parser.add_argument("--ratios", nargs="+", type=float, default=[.9,.8,.7,.6,.5,.4,.3,.2])
    parser.add_argument("--model", default=settings.MODEL)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--output", default="/kaggle/working/results/vibidlqa-figure4")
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
    from src.mask.cluster import derive_head_tree, derive_neuron_tree, calculate_retained_head, calculate_retained_neuron, _budget_clusters
    from src.utils.extract import extract_config, extract_key
    from src.utils.submodule import Architecture
    from src.utils.flops import flops_per_head, flops_per_neuron
    import features

    original_segment = features.segment

    def offset_safe_segment(text):
        segmented = original_segment(text)
        try:
            features.segmented_offsets(text, segmented)
        except ValueError:
            # Keep original characters so BPE offsets still point to the gold span.
            return text
        return segmented

    features.segment = offset_safe_segment
    original_encode_context = features.encode_context

    def encode_legal_context(tokenizer, context, phobert):
        try:
            return original_encode_context(tokenizer, context, phobert)
        except ValueError as error:
            if str(error) not in {
                "PhoBERT token IDs differ from its native tokenizer",
                "Native PhoBERT BPE surface did not align",
                "PhoBERT BPE did not consume the segmented word",
            }:
                raise
        segmented = offset_safe_segment(context)
        mapping = features.segmented_offsets(context, segmented)
        ids, offsets = [], []
        for word in features.re.finditer(r"\S+", segmented):
            surface = word.group()
            native_ids = tokenizer.encode(surface, add_special_tokens=False)
            pieces = tokenizer.bpe(surface).split(" ")
            if (tokenizer.convert_tokens_to_ids(pieces) == native_ids
                    and "".join(piece[:-2] if piece.endswith("@@") else piece for piece in pieces) == surface):
                cursor = word.start()
                for piece in pieces:
                    length = len(piece[:-2] if piece.endswith("@@") else piece)
                    positions = [p for p in mapping[cursor:cursor + length] if p is not None]
                    offsets.append((positions[0], positions[-1] + 1) if positions else None)
                    cursor += length
            else:
                positions = [p for p in mapping[word.start():word.end()] if p is not None]
                span = (positions[0], positions[-1] + 1) if positions else None
                offsets.extend([span] * len(native_ids))
            ids.extend(native_ids)
        if not getattr(encode_legal_context, "reported", False):
            print("PhoBERT offset fallback: native word tokenization for exceptional contexts.", flush=True)
            encode_legal_context.reported = True
        return ids, offsets

    features.encode_context = encode_legal_context
    from qa_train import train
    from model_support import architecture
    assert torch.cuda.is_available(), "Enable T4 GPU and Internet."
    gpu = torch.cuda.get_device_name(0)
    if "T4" not in gpu:
        raise RuntimeError(f"Figure 4 requires a Tesla T4, received {gpu}")
    print(f"GPU: {gpu}", flush=True)
    torch.set_num_threads(4)
    token = os.environ.get("HF_TOKEN")
    revision = HfApi().model_info(args.model, token=token).sha
    out = Path(args.output)
    if args.smoke:
        out = out / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    from dataset import prepare_dataset
    data_dir = out / "data"
    prepare_dataset(data_dir, args.seed)
    os.environ["VLOGQA_DATA_DIR"] = str(data_dir)
    # Validate every context before spending GPU time on any training run.
    from local_data import read_split
    from transformers import AutoTokenizer
    preflight_tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=revision, use_fast=False
    )
    for split in ("train", "dev", "test"):
        rows = read_split(data_dir, split)
        contexts = dict.fromkeys(row[2] for row in rows)
        for index, context in enumerate(contexts):
            try:
                features.encode_context(preflight_tokenizer, context, settings.FAMILY == "phobert")
            except ValueError as error:
                raise ValueError(f"Tokenization preflight failed on {split} context {index}") from error
        print(f"PREFLIGHT {split}: {len(contexts)} unique contexts passed", flush=True)
    del preflight_tokenizer

    config = None
    shared = None
    records = []
    calibration_seconds = 0.0

    def transform(model, dataset, tokenizer, run_dir):
        nonlocal config, shared, calibration_seconds
        torch.cuda.synchronize()
        pruning_start = time.perf_counter()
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
            calibration_seconds = time.perf_counter() - pruning_start
            pruning_start = time.perf_counter()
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
        _, hm = calculate_retained_head(seq_len, config, ta, ht, attention)
        _, nm = calculate_retained_neuron(seq_len, config, tf, nt, neurons)
        layers = config["layer_num"]
        if method == "mc":
            rng = random.Random(args.seed)
            for mask, trees, cost, target in [(hm, ht, hc, ta), (nm, nt, nc, tf)]:
                _, clusters = _budget_clusters(trees, mask.shape[1], cost, target)
                mask.zero_()
                for layer, labels in enumerate(clusters):
                    groups = {}
                    for index, label in enumerate(labels):
                        groups.setdefault(label, []).append(index)
                    mask[layer, [rng.choice(group) for group in groups.values()]] = 1
        elif method == "random":
            rng = random.Random(args.seed)
            for mask in (hm, nm):
                for layer in range(layers):
                    count = int(mask[layer].sum())
                    mask[layer].zero_()
                    mask[layer, rng.sample(range(mask.shape[1]), count)] = 1
        actual = (hc * hm.sum().item() + nc * nm.sum().item()) / (ac + fc)
        if actual > ratio + 1e-6:
            raise ValueError("Mask exceeds FLOPs budget")
        torch.save({"head": hm, "neuron": nm}, run_dir / "masks.pt")
        save(run_dir / "pruning.json", {"target_ratio": ratio, "actual_ratio": actual,
            "allocation": allocation, "ffn_allocation": "global_threshold",
            "method": method, "original_targets": original_targets,
            "heads_per_layer": hm.sum(1).tolist(), "neurons_per_layer": nm.sum(1).tolist(),
            "sequence_length": seq_len, "convention": "Repository attention+FFN MACs; excludes embeddings, QA head, layer norms"})
        arch, _ = architecture(model)
        arch.prune(hm, nm)
        torch.cuda.synchronize()
        save(run_dir / "timing.json", {"pruning_seconds": time.perf_counter() - pruning_start, "shared_calibration_seconds": calibration_seconds})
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

    runs = [(method, ratio) for method in args.methods for ratio in ([1.] if method == "baseline" else args.ratios)]
    for method, ratio in runs:
        run_dir = out / (method if method == "baseline" else f"cs_{ratio:.1f}")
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
        actual = 1.0 if method == "baseline" else json.loads(
            (run_dir / "pruning.json").read_text(encoding="utf-8")
        )["actual_ratio"]
        timing = json.loads((run_dir / "timing.json").read_text()) if method == "cs" else {"pruning_seconds": 0.0}
        timing["fine_tuning_seconds"] = result["training"]["train_runtime"]
        timing["speedup"] = (records[0]["timing"]["fine_tuning_seconds"] /
                             timing["fine_tuning_seconds"]) if records else 1.0
        if method == "cs" and ratio in (.6, .2):
            print("DONE FIGURE4 LEFT", json.dumps({"method": "dual_cp", "target": ratio,
                 "actual": actual, "gpu": gpu, "dev": result["dev"], "test": result["test"],
                 "pruning_seconds": timing["pruning_seconds"] + calibration_seconds}), flush=True)
        records.append({"timing": timing, "method": method, "ratio": ratio, "actual_ratio": actual,
                        "dev": result["dev"], "test": result["test"]})
        print("DONE FIGURE4 RIGHT", json.dumps(records[-1]), flush=True)
        print(f"DONE {method} retained FLOPs={ratio:.1f} | dev EM={result['dev']['EM']:.2f} F1={result['dev']['F1']:.2f}"
              f" | test EM={result['test']['EM']:.2f} F1={result['test']['F1']:.2f}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    if "baseline" in args.methods:
        from left import run_left
        run_left(out / "baseline" / "model", data_dir, out)
    print(json.dumps(records, indent=2), flush=True)


if __name__ == "__main__":
    main()
