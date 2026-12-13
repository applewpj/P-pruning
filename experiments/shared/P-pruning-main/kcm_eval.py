"""Post-fine-tuning KCM evaluation for selected Figure 2/3 tasks. Never trains."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time
import importlib.metadata

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from transformers import (AutoConfig, AutoModelForSequenceClassification,
                          AutoModelForCausalLM, AutoModelForQuestionAnswering,
                          AutoTokenizer, default_data_collator, set_seed)
from src.mask.kcm import (collect_statistics, build_rankings, make_recipe,
                         apply_recipe, select_filters)
from src.utils.data import get_dataset, get_avg_seq_length

GLUE = {"mrpc", "stsb", "sst2", "qnli", "qqp", "mnli"}
LM = {"penn_treebank", "wikitext-2-v1", "wikitext-103-v1"}
QA = {"squad", "squad_v2"}


def batches(dataset, batch_size):
    # Offset maps/IDs in QA validation are metadata, not model inputs.
    columns = [k for k in dataset.column_names if k in
               ("input_ids", "attention_mask", "token_type_ids", "label", "labels")]
    return DataLoader(dataset.select_columns(columns), batch_size=batch_size,
                      collate_fn=default_data_collator, shuffle=False)


@torch.no_grad()
def evaluate(model, dataset, task, batch_size, tokenizer, examples=None):
    model.eval()
    device = next(model.parameters()).device
    predictions, labels, starts, ends = [], [], [], []
    loss_sum, token_count = 0., 0
    for batch in batches(dataset, batch_size):
        batch = {k: v.to(device) for k, v in batch.items()}
        target = batch.pop("labels", None)
        if target is None:
            target = batch.pop("label", None)
        if task in LM:
            result = model(**batch, labels=target)
            count = int((target[:, 1:] != -100).sum())
            loss_sum += float(result.loss) * count
            token_count += count
        elif task in QA:
            result = model(**batch)
            starts.append(result.start_logits.float().cpu().numpy())
            ends.append(result.end_logits.float().cpu().numpy())
        else:
            predictions.append(model(**batch).logits.float().cpu().numpy())
            labels.append(target.cpu().numpy())
    if task in LM:
        loss = loss_sum / token_count
        return {"loss": loss, "perplexity": math.exp(loss) if loss < 709 else None,
                "perplexity_overflow": loss >= 709, "predicted_tokens": token_count}
    if task in QA:
        # Official SQuAD EM/F1 normalization/scoring via evaluate.
        import evaluate as hf_evaluate
        from src.utils.utils_qa import postprocess_qa_predictions
        answers = postprocess_qa_predictions(
            examples, dataset, (np.concatenate(starts), np.concatenate(ends)),
            version_2_with_negative=task == "squad_v2", n_best_size=20,
            max_answer_length=30, null_score_diff_threshold=0.)
        predicted = [{"id": key, "prediction_text": value,
                      **({"no_answer_probability": 0.} if task == "squad_v2" else {})}
                     for key, value in answers.items()]
        references = [{"id": row["id"], "answers": row["answers"]} for row in examples]
        return hf_evaluate.load(task).compute(predictions=predicted, references=references)
    predicted = np.concatenate(predictions)
    target = np.concatenate(labels)
    if task == "stsb":
        from scipy.stats import spearmanr, pearsonr
        return {"spearmanr": float(spearmanr(predicted.ravel(), target).statistic),
                "pearson": float(pearsonr(predicted.ravel(), target).statistic)}
    predicted = predicted.argmax(-1)
    metrics = {"accuracy": float((predicted == target).mean())}
    if task in {"mrpc", "qqp"}:
        from sklearn.metrics import f1_score
        metrics["f1"] = float(f1_score(target, predicted))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Dense task-fine-tuned checkpoint")
    parser.add_argument("--confirm-finetuned", action="store_true", required=True)
    parser.add_argument("--task", choices=sorted(GLUE | LM | QA), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--relative-flops", nargs="+", type=float,
                        default=[.9, .8, .7, .6, .5])
    parser.add_argument("--calibration-examples", type=int, default=2000)
    parser.add_argument("--scale-tokens", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--sigma", type=float, default=1.)
    parser.add_argument("--alpha", type=float, default=.01)
    parser.add_argument("--max-iterations", type=int, default=200)
    parser.add_argument("--stopping", choices=["absolute", "paper-signed"], default="absolute")
    parser.add_argument("--d2-normalization", choices=["l2", "minmax"], default="l2")
    parser.add_argument("--ridge", type=float, default=1e-6)
    parser.add_argument("--no-scale", action="store_true", help="Ablation only, NOT complete KCM")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tokenized-data", help="DatasetDict on disk; train/validation/test, matching checkpoint tokenizer")
    args = parser.parse_args()
    if args.calibration_examples < 1 or args.batch_size < 1:
        parser.error("Calibration size and batch size must be positive")
    set_seed(args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = AutoConfig.from_pretrained(args.checkpoint)
    if (args.task in LM) != (config.model_type == "gpt2") or config.model_type not in {"bert", "gpt2"}:
        parser.error("Use BERT for GLUE/QA or GPT-2 for language modeling")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    factory = (AutoModelForCausalLM if args.task in LM else
               AutoModelForQuestionAnswering if args.task in QA else AutoModelForSequenceClassification)
    model, loading = factory.from_pretrained(args.checkpoint, output_loading_info=True,
                                             attn_implementation="eager")
    if loading["missing_keys"] or loading.get("mismatched_keys"):
        raise ValueError("Checkpoint is incomplete for this task: " + str(loading))
    model.to(args.device).eval()
    # Fingerprint dense weights: recipes must be restored onto this checkpoint.
    fingerprint = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        fingerprint.update(name.encode())
        fingerprint.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    examples = None
    if args.tokenized_data:
        from datasets import load_from_disk
        splits = load_from_disk(args.tokenized_data)
        train = splits["train"]
        evaluation_data = splits["test" if args.task in LM else "validation"]
        if args.task in QA:
            parser.error("QA needs raw examples; omit --tokenized-data for QA")
    else:
        train = get_dataset(args.task, tokenizer, subset="train")
        if args.task in QA:
            evaluation_data, examples = get_dataset(args.task, tokenizer, subset="valid")
        else:
            evaluation_data = get_dataset(args.task, tokenizer, subset="test" if args.task in LM else "valid")
    calibration = train.shuffle(seed=args.seed).select(range(min(args.calibration_examples, len(train))))
    report = {"arguments": vars(args), "checkpoint_sha256": fingerprint.hexdigest(),
              "packages": {name: importlib.metadata.version(name)
                           for name in ("torch", "transformers", "datasets")},
              "paper": "https://proceedings.mlr.press/v202/nova23a/nova23a.pdf",
              "method": "KCM FFN-only independent implementation",
              "gpt2_is_extension": args.task in LM,
              "choices": {"d2": "signed token mean, normalized within layer",
                          "selection": "global top-k; reserve one filter per layer",
                          "scaling": "bounded uniform token reservoir; local teacher-input least squares",
                          "attention": "all heads retained", "no_retraining": True},
              "evaluation_split": "test" if args.task in LM else "validation",
              "calibration_split": "train", "calibration_examples": len(calibration),
              "results": []}

    def save_report():
        (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    report["baseline"] = evaluate(model, evaluation_data, args.task, args.batch_size, tokenizer, examples)
    save_report()
    started = time.perf_counter()
    statistics = collect_statistics(model, batches(calibration, args.batch_size), args.scale_tokens, args.seed)
    scores, diagnostics = build_rankings(model, statistics, args.sigma, args.alpha,
                                         args.max_iterations, args.stopping, args.d2_normalization)
    report["ranking_seconds"] = time.perf_counter() - started
    report["r2_diagnostics"] = diagnostics
    torch.save({"scores": scores, "diagnostics": diagnostics,
                "checkpoint_sha256": report["checkpoint_sha256"]}, output / "ranking.pt")
    for ratio in args.relative_flops:
        row = {"requested_relative_flops": ratio}
        start = time.perf_counter()
        # Budget errors are recorded as infeasible, never replaced by an extension.
        try:
            select_filters(model, scores, ratio, get_avg_seq_length(args.task))
        except ValueError as error:
            row.update(status="infeasible", reason=str(error))
            report["results"].append(row)
            save_report()
            continue
        recipe = make_recipe(model, scores, statistics, ratio, get_avg_seq_length(args.task),
                             scale=not args.no_scale, ridge=args.ridge)
        recipe["checkpoint_sha256"] = report["checkpoint_sha256"]
        recipe["arguments"] = vars(args)
        recipe_path = output / f"recipe_{ratio:.3f}.pt"
        torch.save(recipe, recipe_path)
        pruned = apply_recipe(copy.deepcopy(model), recipe).eval()
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        row.update(status="ok", budget=recipe["budget"], scaling=recipe["scaling"],
                   prune_and_scale_seconds=time.perf_counter() - start,
                   parameters=sum(p.numel() for p in pruned.parameters()),
                   recipe_file=recipe_path.name)
        row["metrics"] = evaluate(pruned, evaluation_data, args.task, args.batch_size, tokenizer, examples)
        print(json.dumps(row, indent=2), flush=True)
        report["results"].append(row)
        save_report()
        del pruned
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
