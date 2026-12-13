"""Evaluate saved VlogQA checkpoints/predictions by original context length."""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import string
import time

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

import settings
from features import SpanWindows, encode_context
from local_data import read_split
from reload_model import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs-root', type=Path, default=Path(__file__).resolve().parent.parent / 'phobert-pruned-checkpoints')
    parser.add_argument('--baseline-dir', type=Path, default=Path(__file__).resolve().parent.parent / 'phobert-vlogqa-checkpoint')
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--ratios', type=float, nargs='+', default=[1., .8, .5, .2])
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--batch-size', type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('Batch size must be positive')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    rows = read_split(args.data_dir, 'dev')
    if len({r[0] for r in rows}) != len(rows):
        raise ValueError('Duplicate dev IDs')
    # Execute the exact metric and span-decoding functions used for training.
    tree = ast.parse(Path(__file__).with_name('qa_train.py').read_text(encoding='utf-8'))
    names = {'norm', 'compare', 'decode', 'score_predictions'}
    functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name in names]
    if len(functions) != len(names):
        raise ValueError('Training scoring functions have changed; review evaluation compatibility')
    namespace = {'Counter': Counter, 'string': string, 'settings': settings}
    exec(compile(ast.Module(body=functions, type_ignores=[]), 'qa_train.py', 'exec'), namespace)
    decode, compare = namespace['decode'], namespace['compare']
    run_dirs = {r: args.runs_root / f'flops_{r:.1f}' for r in args.ratios}
    if 1.0 in run_dirs:
        run_dirs[1.0] = args.baseline_dir
    for run in run_dirs.values():
        if not run.is_dir():
            raise FileNotFoundError(f'Missing run directory: {run}')
        config_path = run / 'run_config.json'
        if config_path.exists():
            config = json.loads(config_path.read_text(encoding='utf-8'))
            for key, value in [('max_length', settings.MAX_LENGTH), ('overlap', settings.STRIDE),
                               ('max_question_tokens', settings.MAX_QUESTION_TOKENS),
                               ('max_answer_tokens', settings.MAX_ANSWER_TOKENS), ('n_best', settings.N_BEST)]:
                if config.get(key) != value:
                    raise ValueError(f'{run}: {key} differs from current settings')
    first = next(iter(run_dirs.values()))
    tokenizer_source = first / 'model'
    if not tokenizer_source.is_dir():
        tokenizer_source = first if (first / 'tokenizer_config.json').exists() else settings.MODEL
    tok = AutoTokenizer.from_pretrained(str(tokenizer_source), use_fast=False)
    lengths = {}
    for _, _, context, _ in rows:
        if context not in lengths:
            lengths[context] = len(encode_context(tok, context, True)[0])
    # Quantiles weighted by questions; tied lengths stay in the same group.
    boundaries = np.quantile([lengths[row[2]] for row in rows], [1/3, 2/3])
    groups = {row[0]: ('short' if lengths[row[2]] <= boundaries[0] else
                      'medium' if lengths[row[2]] <= boundaries[1] else 'long') for row in rows}
    print(f'Dev questions={len(rows)}, distinct contexts={len(lengths)}', flush=True)
    print(f'PhoBERT context-token boundaries: {boundaries.tolist()}', flush=True)
    for name in ['short', 'medium', 'long']:
        subset = [row for row in rows if groups[row[0]] == name]
        if not subset:
            raise ValueError(f'Empty group: {name}')
        counts = [lengths[row[2]] for row in subset]
        print(f'{name}: questions={len(subset)}, contexts={len(set(row[2] for row in subset))}, tokens={min(counts)}..{max(counts)}', flush=True)
    features = None
    metrics = {}
    for ratio, run in run_dirs.items():
        start = time.perf_counter()
        predictions_path = run / 'dev_predictions.json'
        if predictions_path.exists():
            print(f'FLOPs={ratio:g}: reading {predictions_path}', flush=True)
            predictions = json.loads(predictions_path.read_text(encoding='utf-8'))
            if set(predictions) != {row[0] for row in rows}:
                raise ValueError('Saved prediction IDs do not match the full dev split')
        else:
            if features is None:
                features = SpanWindows(rows, False, tok, settings)
            model = (load_model(run) if (run / 'dense_config.json').exists() else
                     AutoModelForQuestionAnswering.from_pretrained(str(run), attn_implementation='eager')).eval().to(args.device)
            starts, ends = [], []
            loader = torch.utils.data.DataLoader(features, batch_size=args.batch_size, shuffle=False)
            with torch.inference_mode():
                for index, batch in enumerate(loader):
                    output = model(**{key: value.to(args.device) for key, value in batch.items()})
                    starts.extend(output.start_logits.cpu().numpy())
                    ends.extend(output.end_logits.cpu().numpy())
                    if index % 100 == 0:
                        print(f'FLOPs={ratio:g}: window batches {index+1}/{len(loader)}', flush=True)
            predictions = decode(rows, features, starts, ends)
            del model
            if args.device == 'cuda':
                torch.cuda.empty_cache()
        metrics[ratio] = {}
        print(f'\nFLOPs={ratio:g}   Group       N     EM       F1     delta_EM delta_F1', flush=True)
        for name in ['short', 'medium', 'long', 'all']:
            subset = [row for row in rows if name == 'all' or groups[row[0]] == name]
            scores = [[compare(predictions[row[0]], answer['text']) for answer in row[3]] for row in subset]
            em = 100 * sum(max(pair[0] for pair in score) for score in scores) / len(scores)
            f1 = 100 * sum(max(pair[1] for pair in score) for score in scores) / len(scores)
            metrics[ratio][name] = (em, f1)
            reference = metrics.get(1., {}).get(name)
            delta = f'{em-reference[0]:+8.2f} {f1-reference[1]:+8.2f}' if reference else '      --       --'
            print(f'             {name:8} {len(subset):5} {em:8.2f} {f1:8.2f} {delta}', flush=True)
        print(f'Elapsed: {time.perf_counter()-start:.1f}s\n', flush=True)


if __name__ == '__main__':
    main()
