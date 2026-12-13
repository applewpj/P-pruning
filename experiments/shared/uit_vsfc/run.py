import gc
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from pyvi import ViTokenizer
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments, default_data_collator, set_seed)

here = Path(__file__).resolve().parent
if (here / "prepare.py").is_file():
    experiments = here.parents[1]
    sys.path[:0] = [str(experiments / "shared/P-pruning-main"),
                    str(experiments / "figure2/vlogqa/postprune")]

from src.mask.collect import collect_hidden_states
from src.mask.cluster import (derive_head_tree, derive_neuron_tree, calculate_retained_head,
                              calculate_retained_neuron, _budget_clusters)
from src.utils.flops import flops_per_head, flops_per_neuron
from src.utils.extract import extract_config, extract_key
from src.utils.submodule import Architecture
import kcm
import mask_tuning
from utils.arch import MaskNeurons

MODEL = "vinai/phobert-base"


def load_uit_vsfc():
    repo = "uitnlp/vietnamese_students_feedback"
    api = HfApi()
    revision = api.dataset_info(repo, revision="refs/convert/parquet", token=False).sha
    files = api.list_repo_files(repo, repo_type="dataset", revision=revision, token=False)
    expected = {"train": 11426, "validation": 1583, "test": 3166}
    data_files = {}
    for split in expected:
        shards = sorted(name for name in files
                        if name.startswith(f"default/{split}/") and name.endswith(".parquet"))
        if not shards:
            raise RuntimeError(f"No official UIT-VSFC Parquet shards for {split} at {revision}")
        data_files[split] = [hf_hub_download(repo, name, repo_type="dataset",
                                             revision=revision, token=False) for name in shards]
    data = load_dataset("parquet", data_files=data_files)
    for split, count in expected.items():
        if (len(data[split]) != count or "sentence" not in data[split].column_names
                or set(data[split]["sentiment"]) != {0, 1, 2}):
            raise ValueError(f"Unexpected UIT-VSFC schema or row count for {split}")
    print(f"UIT-VSFC Parquet revision {revision}: {expected}", flush=True)
    return data


def architecture(model):
    key = dict(extract_key("bert_classifier"), prefix="roberta.encoder")
    config = extract_config("bert", model)
    return Architecture(model, key, config), config


def main(args):
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment runner requires a CUDA GPU.")
    gpu = torch.cuda.get_device_name(0)
    if args.experiment == "figure4" and "T4" not in gpu:
        raise RuntimeError(f"Expected T4, got {gpu}")
    torch.set_num_threads(4)
    model_name = args.model
    local_only = args.kaggle_checkpoint
    if local_only:
        required = ("config.json", "vocab.txt", "bpe.codes")
        candidates = [
            folder for folder in {p.parent for p in Path("/kaggle/input").rglob("config.json")}
            if all((folder / name).is_file() for name in required)
            and any((folder / name).is_file() for name in ("pytorch_model.bin", "model.safetensors"))
        ]
        if len(candidates) != 1:
            raise RuntimeError(f"Expected one complete PhoBERT checkpoint under /kaggle/input; found {candidates}")
        model_name = str(candidates[0])
    token = False if local_only or args.model == MODEL else None
    print(f"Loading model {model_name}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=token, local_files_only=local_only)
    raw = load_uit_vsfc()
    def encode(batch):
        encoded = tokenizer([ViTokenizer.tokenize(x) for x in batch["sentence"]],
                            padding="max_length", truncation=True, max_length=128)
        encoded["labels"] = batch["sentiment"]
        return encoded
    data = {key: split.map(encode, batched=True, remove_columns=split.column_names)
            for key, split in raw.items()}
    if args.smoke:
        data = {key: split.select(range(min(len(split), 128))) for key, split in data.items()}
    print("DATA", gpu, {key: len(split) for key, split in data.items()}, flush=True)
    out = Path("/kaggle/working")
    from tempfile import mkdtemp
    work = Path(mkdtemp(prefix="uit-vsfc-"))
    work.mkdir(exist_ok=True)
    def save(path, value):
        print("CALIBRATION", json.dumps({k:v for k,v in value.items() if k != "train_window_indices"}), flush=True)
    shared = None
    calibration_seconds = 0.0

    def metrics(predictions, labels):
        predicted = predictions.argmax(-1)
        return {"accuracy": 100 * accuracy_score(labels, predicted),
                "macro_f1": 100 * f1_score(labels, predicted, labels=[0, 1, 2],
                                           average="macro", zero_division=0)}

    def trainer_for(model, name):
        settings = TrainingArguments(output_dir=str(work / name),
            per_device_train_batch_size=16, per_device_eval_batch_size=16,
            num_train_epochs=1 if args.smoke else 4, learning_rate=2e-5,
            eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
            load_best_model_at_end=True, metric_for_best_model="macro_f1",
            fp16=True, report_to=[], seed=args.seed)
        return Trainer(model=model, args=settings, train_dataset=data["train"],
                       eval_dataset=data["validation"], data_collator=default_data_collator,
                       compute_metrics=lambda pred: metrics(pred.predictions, pred.label_ids))

    def transform(model, dataset, tokenizer, run_dir):
        nonlocal shared, calibration_seconds
        torch.cuda.synchronize()
        pruning_start = time.perf_counter()
        _, config = architecture(model)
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
        seq_len = 128  # Actual padded length for this model family.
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
        arch, _ = architecture(model)
        arch.prune(hm, nm)
        torch.cuda.synchronize()
        timing.update(actual=actual, pruning_seconds=time.perf_counter()-pruning_start+calibration_seconds)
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


    runs = [("baseline", 1.)]
    runs += [(m, .6) for m in ("random", "mc", "cs")] if args.experiment == "table2" else [
        ("cs", r) for r in (.9,.8,.7,.6,.5,.4,.3,.2)]
    baseline_time = None
    checkpoint = work / "dense"
    for method, ratio in runs:
        print(f"START {method} FLOPs={ratio}", flush=True)
        set_seed(args.seed)
        timing = {"actual": ratio}
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=3, attn_implementation="eager", token=token, local_files_only=local_only)
        if method != "baseline":
            model = transform(model, data["train"], tokenizer, work)
        trainer = trainer_for(model, f"{method}-{ratio}")
        torch.cuda.synchronize()
        start = time.perf_counter()
        trainer.train()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if method == "baseline":
            baseline_time = elapsed
            if args.experiment == "figure4":
                trainer.save_model(str(checkpoint))
        scores = {}
        for split in ("validation", "test"):
            prediction = trainer.predict(data[split])
            scores["dev" if split == "validation" else split] = metrics(
                prediction.predictions, prediction.label_ids)
        result = dict(method=method, target=ratio, fine_tuning_seconds=elapsed,
                      speedup=baseline_time / elapsed, **timing, **scores)
        print("DONE TABLE2" if args.experiment == "table2" else "DONE FIGURE4 RIGHT",
              json.dumps(result), flush=True)
        if args.experiment == "figure4" and method == "cs" and ratio in (.2,.6):
            print("DONE FIGURE4 LEFT", json.dumps(result | {"method":"ours"}), flush=True)
        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()
    if args.experiment == "figure4":
        postprune(checkpoint, data, trainer_for, metrics, args.seed)


def postprune(checkpoint, data, trainer_for, metrics, seed):
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(data["train"]), generator=generator)[:128].tolist()
    calibration = DataLoader(data["train"].select(indices), batch_size=2,
                             collate_fn=default_data_collator)
    for method in ("kcm", "mask_tuning"):
        for ratio in (.6, .2):
            print(f"START FIGURE4 LEFT {method} FLOPs={ratio}", flush=True)
            model = AutoModelForSequenceClassification.from_pretrained(
                checkpoint, attn_implementation="eager").cuda().eval()
            label = method
            heads = None
            torch.cuda.synchronize()
            started = time.perf_counter()
            if method == "kcm":
                batches = [{k: v.cuda() for k, v in batch.items() if k != "labels"}
                           for batch in calibration]
                stats = kcm.collect_statistics(model, batches, scale_tokens=512, seed=seed)
                scores, _ = kcm.build_rankings(model, stats)
                attention, cost, count = kcm.flops_budget(model, 128)
                total = attention + cost * count
                retained = attention
                if ratio == .2:
                    label = "kcm_head_extension"
                    layers = model.config.num_hidden_layers
                    width = model.config.num_attention_heads
                    keep = max(1, int(ratio * width))
                    head_rng = torch.Generator().manual_seed(seed)
                    heads = torch.zeros(layers, width)
                    for layer in range(layers):
                        heads[layer, torch.randperm(width, generator=head_rng)[:keep]] = 1
                    retained = attention * keep / width
                    heads = heads.cuda()
                recipe = kcm.make_recipe(model, scores, stats,
                                         ratio + (attention - retained) / total, 128)
                actual = (retained + cost * sum(int(m.sum()) for m in recipe["masks"])) / total
                kcm.apply_recipe(model, recipe)
            else:
                hg, ng = mask_tuning.collect_gradients(model, calibration)
                heads, neurons, audit = mask_tuning.build_masks(model, hg, ng, calibration, ratio, 128)
                actual = audit["actual_relative_flops"]
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            scores = {}
            from contextlib import nullcontext
            context = MaskNeurons(model, neurons.cuda()) if method == "mask_tuning" else nullcontext()
            with context, torch.inference_mode():
                for split in ("validation", "test"):
                    outputs, labels = [], []
                    for batch in DataLoader(data[split], batch_size=16, collate_fn=default_data_collator):
                        labels.extend(batch.pop("labels").tolist())
                        inputs = {k: v.cuda() for k, v in batch.items()}
                        if heads is not None:
                            inputs["head_mask"] = heads.cuda()
                        outputs.append(model(**inputs).logits.cpu().numpy())
                    scores["dev" if split == "validation" else split] = metrics(
                        np.concatenate(outputs), np.asarray(labels))
            print("DONE FIGURE4 LEFT", json.dumps(dict(method=label, target=ratio, actual=actual,
                  pruning_seconds=elapsed, **scores)), flush=True)
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=["table2", "figure4"], required=True)
    parser.add_argument("--model", choices=[MODEL, "vinai/phobert-base-v2"], default=MODEL)
    parser.add_argument("--kaggle-checkpoint", action="store_true")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args())
